"""Fleet reward with sustained in-band formation reward and safety costs."""

from dataclasses import dataclass

import numpy as np

from .topology import Topology


@dataclass(frozen=True)
class RewardSettings:
    spacing: float
    hull_radius: float
    clearance: float
    goal_radius: float
    progress_weight: float
    formation_weight: float
    formation_tolerance_m: float
    safety_weight: float
    collision_weight: float
    step_weight: float
    success_weight: float
    formation_hold_bonus_weight: float = 0.0

    def __post_init__(self):
        if any(not np.isfinite(x) or (x < 0 if k in ("progress_weight", "formation_hold_bonus_weight") else x <= 0)
               for k, x in vars(self).items()):
            raise ValueError("Geometric scales and reward weights must be finite and positive")
        if not 0 < self.formation_tolerance_m < self.spacing:
            raise ValueError("Formation tolerance must fit within spacing")


@dataclass
class PhysicsTrace:
    """Contains the start sample and EVERY subsequent physics tick in the interval.

    obstacle_distances[t,i] is distance from center to the closed static obstacle
    set (zero inside). It is NOT a 10 Hz scan minimum or a hull distance.
    The backend owns how validated static geometry distances are obtained.
    contacts are native physical contact flags, retained as an extra conservative
    collision check (the paper's enclosing disks can trigger even before contact).
    """

    positions: np.ndarray
    obstacle_distances: np.ndarray
    contacts: np.ndarray
    times: np.ndarray

    def validate(self):
        p = np.asarray(self.positions)
        if p.ndim != 3 or p.shape[-1] != 2 or len(p) < 2 or p.shape[1] < 1:
            raise ValueError("Physics trace requires (ticks+1, n, 2) positions")
        shape = p.shape[:2]
        distances = np.asarray(self.obstacle_distances)
        times = np.asarray(self.times)
        if distances.shape != shape or np.shape(self.contacts) != shape:
            raise ValueError("Distances and contacts must cover each boat at every physics tick")
        if not np.isfinite(p).all() or not np.isfinite(distances).all() or np.any(distances < 0):
            raise ValueError("Invalid center-to-obstacle distance or position")
        if times.shape != (len(p),) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("Trace timestamps must be finite and strictly increasing")
        return self


def evaluate(trace: PhysicsTrace, old_topology: Topology, goal, cfg: RewardSettings):
    trace.validate()
    p = np.asarray(trace.positions, dtype=np.float64)
    n = p.shape[1]
    if len(old_topology.parents) != n:
        raise ValueError("Old topology does not match trace identities")
    static = np.asarray(trace.obstacle_distances) - cfg.hull_radius
    if n > 1:
        pair = np.linalg.norm(p[:, :, None] - p[:, None, :], axis=-1) - 2 * cfg.hull_radius
        pair[:, np.arange(n), np.arange(n)] = np.inf
        clearance = np.minimum(static, pair.min(axis=2)).min(axis=0)
    else:
        clearance = static.min(axis=0)
    disk_collision = clearance <= 0
    contacts = np.asarray(trace.contacts, dtype=bool).any(axis=0)
    collision = disk_collision | contacts
    safety = np.maximum(0, 1 - clearance / cfg.clearance)
    formation = np.zeros(n)  # Old endpoint normalized error remains a diagnostic.
    quality_after = np.zeros(n)
    formation_reward = np.zeros(n)
    formation_hold_bonus = np.zeros(n)
    for i, parents in enumerate(old_topology.parents):
        if not parents:
            continue  # Leader has no parent and receives no upper formation reward.
        parent_indices = np.asarray(parents) - 1
        new_distance = np.linalg.norm(p[-1, parent_indices] - p[-1, i], axis=1)
        new_error = np.abs(new_distance - cfg.spacing)
        new_quality = np.maximum(0, 1 - new_error / cfg.formation_tolerance_m)
        quality_after[i] = new_quality.mean()
        formation[i] = new_error.mean() / cfg.spacing
        # Reward each interval spent near nominal spacing. Error outside the
        # tolerance incurs a continuous penalty. Parent edges are averaged so
        # deputy/follower rewards have the same maximum of formation_weight.
        formation_reward[i] = cfg.formation_weight * (
            quality_after[i]
            - np.maximum(0, new_error - cfg.formation_tolerance_m).mean() / cfg.spacing
        )
        # A smooth, repeated reward for holding parent spacing. This gives a
        # recovery signal just outside the narrow positive formation band,
        # without amplifying the penalty when followers are far away.
        formation_hold_bonus[i] = cfg.formation_hold_bonus_weight * np.exp(
            -np.square(new_error / (2 * cfg.formation_tolerance_m))).mean()
    goal = np.asarray(goal, dtype=float)
    if goal.shape != (2,) or not np.isfinite(goal).all():
        raise ValueError("Invalid mission goal")
    goal_distances = np.maximum(0, np.linalg.norm(p[:, 0] - goal, axis=1) - cfg.goal_radius)
    progress = (goal_distances[0] - goal_distances[-1]) / cfg.spacing
    arrived = np.linalg.norm(p[-1] - goal, axis=1) <= cfg.goal_radius
    success = bool(arrived.all() and not collision.any())
    progress_terms = np.zeros(n)
    progress_terms[0] = cfg.progress_weight * progress
    terms = dict(
        progress=progress_terms,
        formation=formation_reward + formation_hold_bonus,
        safety=-cfg.safety_weight * safety,
        collision=-cfg.collision_weight * collision.astype(float),
        step=np.full(n, -cfg.step_weight),
        success=np.full(n, cfg.success_weight * success),
    )
    return dict(
        reward=sum(terms.values()).astype(np.float32), terms=terms,
        clearance=clearance, collision=collision, disk_collision=disk_collision,
        native_contact=contacts, formation_cost=formation,
        formation_hold_bonus=formation_hold_bonus,
        formation_quality_after=quality_after, success=success,
        terminated=bool(success or collision.any()),
        # Time limits do not enter terminated; the orchestrator sets truncated.
    )
