"""Upper-layer rollout and an explicit synchronous physics-backend contract.

No four calls to single-boat env.step(): all boats must advance in ONE physics
world/tick. This module is runnable with test backends; a native backend must
provide per-boat sensors/PI and center-to-static-obstacle distances at 60 Hz.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .observations import Snapshot, encode
from .rewards import PhysicsTrace, RewardSettings, evaluate
from .topology import PositionBroadcast, reconstruct


@dataclass
class FleetFrame:
    snapshot: Snapshot
    navigation_observations: np.ndarray
    gps_positions: np.ndarray
    estimated_headings_rad: np.ndarray
    obstacle_distances: np.ndarray
    contacts: np.ndarray
    time_s: float

    def detached(self):
        """Own all arrays: native/shared-memory clients may recycle their buffers."""
        s = self.snapshot
        return FleetFrame(
            Snapshot(*(np.asarray(a).copy() for a in
                       (s.positions,s.headings,s.body_velocities,s.lidar))),
            *(np.asarray(a).copy() for a in
              (self.navigation_observations,self.gps_positions,self.estimated_headings_rad,
               self.obstacle_distances,self.contacts)),
            float(self.time_s),
        )

    def validate(self, n, rays):
        self.snapshot.validate()
        if self.snapshot.lidar.shape != (n, rays):
            raise ValueError("Fleet size or LiDAR resolution changed")
        for a, shape in ((self.navigation_observations, (n, 40)), (self.gps_positions, (n, 2)),
                         (self.estimated_headings_rad, (n,)), (self.obstacle_distances, (n,)), (self.contacts, (n,))):
            if np.shape(a) != shape or not np.isfinite(a).all():
                raise ValueError("Invalid backend fleet sensor/geometry frame")
        if np.any(self.obstacle_distances < 0) or not np.isfinite(self.time_s):
            raise ValueError("Invalid backend geometry distance/time")
        return self


class PhysicsBackend(Protocol):
    """Integration seam, NOT a replacement for the original navigation code.

    reset must place exactly four boats for formation training.
    Each step advances all boats by one physics tick with independent PI state.
    Previous-command/PI/scan-history fields in the 74D observations are per boat.
    obstacle_distances excludes other USVs; intervehicle distances are calculated
    here. Do not substitute stale LiDAR minima for static-geometry distances.
    """

    def reset(self, seed: int) -> FleetFrame: ...
    def step(self, velocity_references: np.ndarray) -> FleetFrame: ...
    def close(self) -> None: ...


@dataclass
class UpperState:
    leader: np.ndarray
    nonleaders: np.ndarray
    roles: np.ndarray
    topology: object


class FormationEnvironment:
    def __init__(self, backend: PhysicsBackend, navigation, team_size, rays, goal, reward: RewardSettings,
                 upper_period_s, physics_dt_s, navigation_period_s, max_upper_steps, waypoint_low, waypoint_high,
                 radius_min=3., radius_max=5., waypoint_projector=None, leader_speed_cap_mps=None,
                 leader_controller=None):
        self.radius_min, self.radius_max = radius_min, radius_max
        self.waypoint_projector = waypoint_projector
        self.leader_speed_cap_mps = leader_speed_cap_mps
        self.leader_controller = leader_controller
        if leader_speed_cap_mps is not None and not 0 < leader_speed_cap_mps <= 1:
            raise ValueError("Leader speed cap must be in (0,1] m/s")
        self.backend, self.navigation = backend, navigation
        self.team_size, self.rays, self.goal, self.reward_settings = team_size, rays, np.asarray(goal), reward
        self.physics_dt = physics_dt_s
        if any(not np.isfinite(v) or v <= 0 for v in (upper_period_s, physics_dt_s, navigation_period_s)):
            raise ValueError("Control periods must be finite and positive")
        ratio, nav_ratio = upper_period_s / physics_dt_s, navigation_period_s / physics_dt_s
        if not np.isclose(ratio, round(ratio)) or not np.isclose(nav_ratio, round(nav_ratio)):
            raise ValueError("Control periods must be integer physics tick multiples")
        self.upper_ticks, self.nav_ticks = int(round(ratio)), int(round(nav_ratio))
        if self.upper_ticks < self.nav_ticks or self.upper_ticks % self.nav_ticks:
            raise ValueError("Upper interval must contain an integer number of navigation decisions")
        if team_size not in (1, 4) or max_upper_steps < 1:
            raise ValueError("This project trains a single leader or a four-USV team")
        self.max_steps = max_upper_steps
        self.low, self.high = np.asarray(waypoint_low), np.asarray(waypoint_high)
        if self.low.shape != (2,) or self.high.shape != (2,) or not np.isfinite([self.low,self.high]).all() or np.any(self.low>=self.high):
            raise ValueError("Invalid absolute waypoint domain")
        self.done = True

    def _state(self):
        p = self.frame.snapshot.positions
        packets = [dict(cycle=self.steps, vehicle_id=i+1, position=p[i].copy()) for i in range(self.team_size)]
        broadcast = self.communication.exchange(self.steps, packets)
        # The paper's AHC is reconstructed by every receiver from the same
        # cycle snapshot. This check protects decentralized execution against
        # a future communication/backend change that splits their views.
        local_topologies = tuple(reconstruct(received) for received in broadcast)
        topology = local_topologies[0]
        if any(other != topology for other in local_topologies[1:]):
            raise RuntimeError("Agents reconstructed different AHC parent graphs")
        history = None
        if self.waypoint_projector is not None:
            history = np.zeros((self.team_size-1, 3), dtype=np.float32)
            if self.last_waypoints is not None:
                history[:, :2] = self.last_waypoints-p[1:]
                history[:, 2] = [float(topology.parents[i+1] == self.last_parent_sets[i]
                                       and np.linalg.norm(history[i, :2]) > 1e-5)
                                 for i in range(self.team_size-1)]
        leader, nonleaders, roles = encode(self.frame.snapshot, topology, self.goal,
                                          self.reward_settings.spacing, history)
        return UpperState(leader, nonleaders, roles, topology)

    def reset(self, seed):
        self.frame = self.backend.reset(seed).validate(self.team_size, self.rays).detached()
        self.steps, self.done = 0, False
        self.last_waypoints = None
        self.last_parent_sets = None
        self.communication = PositionBroadcast(self.team_size)
        self.current = self._state()
        return self.current

    def step(self, waypoints):
        if self.done:
            raise RuntimeError("Reset before stepping an ended episode")
        waypoints = np.asarray(waypoints, dtype=np.float64).copy()
        if waypoints.shape != (self.team_size, 2) or not np.isfinite(waypoints).all():
            raise ValueError("One complete inertial waypoint per physical boat is required")
        if self.team_size == 4 and not np.allclose(waypoints[0], self.goal, rtol=0, atol=1e-7):
            raise ValueError("Leader must navigate directly to the mission goal")
        offsets = waypoints[1:].astype(np.float64) - self.frame.snapshot.positions[1:]
        radius = np.linalg.norm(offsets, axis=1)
        if np.any(radius < self.radius_min-1e-5) or np.any(radius > self.radius_max+1e-5):
            raise ValueError("Follower waypoint must start 3-5m (configured annulus) from boat center")
        if self.waypoint_projector is not None and not self.waypoint_projector.feasible(
                offsets, self.current.nonleaders, self.current.roles,
                allow_relaxed=self.waypoint_projector.turn_fallback).all():
            raise ValueError("Follower waypoint violates parent sector, selected obstacle screen or applicable 30-degree turn limit")
        old_topology = self.current.topology
        frames = [self.frame]
        refs = None
        leader_speed_reference_max = 0.0
        info = None
        for tick in range(self.upper_ticks):
            if tick % self.nav_ticks == 0:
                f = self.frame
                if self.leader_controller is None:
                    refs = self.navigation.executed_references(f.navigation_observations, f.gps_positions,
                                                              f.estimated_headings_rad, waypoints)
                else:
                    refs = np.empty((self.team_size, 2), dtype=np.float32)
                    refs[1:] = self.navigation.executed_references(
                        f.navigation_observations[1:], f.gps_positions[1:],
                        f.estimated_headings_rad[1:], waypoints[1:])
                    refs[0] = self.leader_controller.reference(
                        f.snapshot.positions[0], f.snapshot.headings[0], f.snapshot.positions[1:])
                if self.leader_speed_cap_mps is not None:
                    # Cap only the leader's forward-speed reference; preserve
                    # the frozen navigation policy's yaw-rate reference.
                    refs[0, 0] = min(refs[0, 0], self.leader_speed_cap_mps)
                leader_speed_reference_max = max(leader_speed_reference_max, float(refs[0, 0]))
            previous_time = self.frame.time_s
            self.frame = self.backend.step(refs.copy()).validate(self.team_size, self.rays).detached()
            if not np.isclose(self.frame.time_s - previous_time, self.physics_dt, rtol=1e-5, atol=1e-8):
                raise RuntimeError("Backend skipped physics ticks; clearance monitoring is invalid")
            frames.append(self.frame)
            # Collision and team success stop the interval immediately; waypoint
            # arrivals alone never terminate the formation environment.
            latest = PhysicsTrace(np.stack([frames[0].snapshot.positions, self.frame.snapshot.positions]),
                                  np.stack([frames[0].obstacle_distances, self.frame.obstacle_distances]),
                                  np.stack([frames[0].contacts, self.frame.contacts]),
                                  np.array([frames[0].time_s, self.frame.time_s]))
            if evaluate(latest, old_topology, self.goal, self.reward_settings)["terminated"]:
                break
        trace = PhysicsTrace(np.stack([f.snapshot.positions for f in frames]),
                             np.stack([f.obstacle_distances for f in frames]),
                             np.stack([f.contacts for f in frames]), np.array([f.time_s for f in frames]))
        info = evaluate(trace, old_topology, self.goal, self.reward_settings)
        self.steps += 1
        if self.waypoint_projector is not None:
            self.last_waypoints = waypoints[1:].copy()
            self.last_parent_sets = old_topology.parents[1:]
        next_state = self._state()
        truncated = self.steps >= self.max_steps and not info["terminated"]
        self.done = info["terminated"] or truncated
        self.current = next_state
        info.update(truncated=truncated, physics_ticks=len(frames)-1,
                    duration_s=trace.times[-1]-trace.times[0], waypoints=waypoints.copy(),
                    relative_actions=offsets.astype(np.float32),
                    leader_speed_reference_max=leader_speed_reference_max,
                    old_parents=old_topology.parents, next_parents=next_state.topology.parents,
                    next_positions=self.frame.snapshot.positions.copy())
        return next_state, info

    def close(self):
        self.backend.close()
