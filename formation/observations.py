"""Exact high-level feature layout; no global mission goal in nonleader inputs."""

from dataclasses import dataclass

import numpy as np

from .topology import Topology, role_indices


@dataclass
class Snapshot:
    """All boats at one high-level boundary, ordered by immutable physical ID.

    pose=(x,y,yaw rad), velocity=(surge,sway,yaw rate rad/s), lidar=ranges m.
    Low-level 74D inputs are kept separately by the backend, not appended here.
    """

    positions: np.ndarray
    headings: np.ndarray
    body_velocities: np.ndarray
    lidar: np.ndarray

    def validate(self):
        p = np.asarray(self.positions)
        n = len(p)
        expected = ((p, (n, 2)), (self.headings, (n,)), (self.body_velocities, (n, 3)))
        if any(np.shape(x) != shape or not np.isfinite(x).all() for x, shape in expected):
            raise ValueError("Invalid synchronized fleet pose/velocity snapshot")
        if np.ndim(self.lidar) != 2 or len(self.lidar) != n or self.lidar.shape[1] < 1:
            raise ValueError("LiDAR must have shape (n, N_ray)")
        if not np.isfinite(self.lidar).all() or np.any(self.lidar < 0):
            raise ValueError("LiDAR ranges must be finite, nonnegative metres")
        return self


def encode(snapshot: Snapshot, topology: Topology, goal, spacing, previous_offsets=None):
    """Return leader and role-conditioned follower observations.

    Constrained runs insert the preceding executed inertial offset and a valid
    flag immediately before the six parent features, preserving their layout.
    """
    snapshot.validate()
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Nominal spacing must be positive")
    p = np.asarray(snapshot.positions)
    if len(topology.parents) != len(p):
        raise ValueError("Topology and snapshot identities differ")
    goal = np.asarray(goal)
    if goal.shape != (2,) or not np.isfinite(goal).all():
        raise ValueError("Mission goal must have two finite coordinates")
    local = np.concatenate(
        (snapshot.lidar, p, np.asarray(snapshot.headings)[:, None], snapshot.body_velocities), axis=1
    )
    leader = np.concatenate((local[0], (goal - p[0]) / spacing)).astype(np.float32)
    followers = []
    if previous_offsets is not None:
        previous_offsets = np.asarray(previous_offsets, dtype=np.float32)
        if previous_offsets.shape != (len(p)-1, 3) or not np.isfinite(previous_offsets).all():
            raise ValueError("Previous follower offsets need shape (n-1,3)")
    for i in range(1, len(p)):
        slots, mask = np.zeros((2, 2)), np.zeros(2)
        for q, parent in enumerate(sorted(topology.parents[i])):
            slots[q] = (p[parent - 1] - p[i]) / spacing
            mask[q] = 1
        history = previous_offsets[i-1] if previous_offsets is not None else np.empty(0)
        followers.append(np.concatenate((local[i], history, slots.ravel(), mask)))
    obs = np.asarray(followers, dtype=np.float32).reshape(len(p) - 1, local.shape[1] + 6 + (3 if previous_offsets is not None else 0))
    return leader, obs, role_indices(topology.roles[1:])
