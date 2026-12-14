"""Parent-aware temporal shield for follower waypoints.

The geometry provider is the active physics backend's closed-obstacle distance
oracle. The shield changes only the upper waypoint; the frozen 74D navigation
policy and each boat's PI controller remain untouched.
"""

import math

import numpy as np
import torch

from .waypoints import parent_sector


def _wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


class SafeWaypointProjector:
    def __init__(self, geometry, radius_min, radius_max, center_clearance_m, max_turn_deg,
                 turn_fallback=False, safety_mode="map", lidar_block_range_m=5.0):
        if not callable(getattr(geometry, "center_distances", None)):
            raise TypeError("Constrained training requires backend static-obstacle distances")
        if not 0 < radius_min < radius_max or center_clearance_m <= 0 or not 0 < max_turn_deg <= 180:
            raise ValueError("Invalid safe waypoint geometry or turn limit")
        self.geometry = geometry
        self.radius_min = float(radius_min)
        self.radius_max = float(radius_max)
        self.center_clearance_m = float(center_clearance_m)
        self.max_turn_rad = math.radians(max_turn_deg)
        self.turn_fallback = bool(turn_fallback)
        if safety_mode not in ("map", "lidar_5m"):
            raise ValueError("Unknown waypoint safety mode")
        if not np.isfinite(lidar_block_range_m) or lidar_block_range_m <= 0:
            raise ValueError("LiDAR blocking range must be positive")
        self.safety_mode = safety_mode
        self.lidar_block_range_m = float(lidar_block_range_m)

    def _limits(self, observations, roles):
        obs = np.asarray(observations, dtype=np.float32)
        roles = np.asarray(roles, dtype=np.int64)
        if obs.ndim != 2 or obs.shape[1] != 45 or roles.shape != (len(obs),):
            raise ValueError("Constrained waypoints require 45D follower observations")
        if not np.isfinite(obs).all():
            raise ValueError("Nonfinite constrained waypoint observation")
        center, half = parent_sector(torch.from_numpy(obs), torch.from_numpy(roles))
        center, half = center.numpy().astype(float), half.numpy().astype(float)
        lower, upper = center-half, center+half
        history = obs[:, -9:-7]
        has_history = obs[:, -7] > .5
        previous_angle = center + _wrap(np.arctan2(history[:, 1], history[:, 0])-center)
        lower = np.where(has_history, np.maximum(lower, previous_angle-self.max_turn_rad), lower)
        upper = np.where(has_history, np.minimum(upper, previous_angle+self.max_turn_rad), upper)
        return obs[:, 30:32].astype(float), center, lower, upper

    def _safe_offsets(self, offsets, observations, row_indices):
        offsets = np.asarray(offsets, dtype=float)
        obs = np.asarray(observations, dtype=np.float32)
        indices = np.asarray(row_indices, dtype=np.int64)
        if self.safety_mode == "lidar_5m":
            # reduce_lidar() bins local-frame bearings from -pi to +pi into
            # 30 sectors. Every return counts, including another USV.
            local_angle = _wrap(np.arctan2(offsets[:, 1], offsets[:, 0]) - obs[indices, 32])
            sector = np.clip(np.floor((local_angle + math.pi) * 30 / (2 * math.pi)).astype(int), 0, 29)
            return obs[indices, sector] >= self.lidar_block_range_m
        points = obs[indices, 30:32].astype(float) + offsets
        threshold = self.center_clearance_m - 1e-6
        accelerated = getattr(self.geometry, "safe_mask", None)
        if callable(accelerated):
            return np.asarray(accelerated(points, threshold), dtype=bool)
        result = []
        for start in range(0, len(points), 1024):
            result.append(np.asarray(self.geometry.center_distances(points[start:start+1024]), dtype=float)
                          >= threshold)
        return np.concatenate(result) if result else np.empty(0, dtype=bool)

    def feasible(self, offsets, observations, roles, allow_relaxed=False):
        action = np.asarray(offsets, dtype=float)
        origin, center, lower, upper = self._limits(observations, roles)
        if action.shape != (len(origin), 2) or not np.isfinite(action).all():
            raise ValueError("One finite offset per follower observation is required")
        radius = np.linalg.norm(action, axis=1)
        angle = center + _wrap(np.arctan2(action[:, 1], action[:, 0])-center)
        safe = self._safe_offsets(action, observations, np.arange(len(action)))
        if allow_relaxed and self.turn_fallback:
            _, half = parent_sector(torch.from_numpy(np.asarray(observations, dtype=np.float32)),
                                    torch.from_numpy(np.asarray(roles, dtype=np.int64)))
            lower, upper = center-half.numpy(), center+half.numpy()
        return ((radius >= self.radius_min-1e-5) & (radius <= self.radius_max+1e-5)
                & (lower <= upper+1e-8)
                & (angle >= lower-1e-6) & (angle <= upper+1e-6)
                & safe)

    def project(self, offsets, observations, roles, active=None, return_details=False):
        """Return closest sampled feasible offsets and a feasibility mask.

        Raw policy output is tried first. Unsafe rows search the exact parent
        wedge intersected with the prior-direction wedge only when parents
        are unchanged, then 3-5m radii.
        In map mode, clearance uses exact static geometry. In LiDAR mode,
        any return within the configured range blocks its 12-degree sector,
        including returns from other USVs.
        """
        action = np.asarray(offsets, dtype=float)
        origin, center, lower, upper = self._limits(observations, roles)
        if action.shape != (len(origin), 2) or not np.isfinite(action).all():
            raise ValueError("One finite offset per follower observation is required")
        active = np.ones(len(action), bool) if active is None else np.asarray(active, dtype=bool)
        if active.shape != (len(action),):
            raise ValueError("Active mask shape mismatch")
        answer = action.copy()
        good = np.zeros(len(action), bool)
        actual_turn_deg = np.zeros(len(action), dtype=float)
        relaxation_deg = np.zeros(len(action), dtype=float)
        valid_interval = lower <= upper+1e-8
        raw_radius = np.linalg.norm(action, axis=1)
        raw_angle = center + _wrap(np.arctan2(action[:, 1], action[:, 0])-center)
        raw_safe = self._safe_offsets(action, observations, np.arange(len(action)))
        good[active] = (valid_interval[active]
                        & (raw_radius[active] >= self.radius_min-1e-5)
                        & (raw_radius[active] <= self.radius_max+1e-5)
                        & (raw_angle[active] >= lower[active]-1e-6)
                        & (raw_angle[active] <= upper[active]+1e-6)
                        & raw_safe[active])
        def search(i, low, high, dense=False):
            desired_angle = float(np.clip(raw_angle[i], low, high))
            desired_radius = float(np.clip(raw_radius[i], self.radius_min, self.radius_max))
            stages = ((13, 5), (73, 9))
            if dense:
                stages += ((max(2, int(math.ceil((high-low)/math.radians(.25)))+1), 41),)
            for angular_count, radial_count in stages:
                angles = np.unique(np.r_[desired_angle, np.linspace(low, high, angular_count)])
                radii = np.unique(np.r_[desired_radius, np.linspace(self.radius_min, self.radius_max, radial_count)])
                candidate = (radii[:, None, None]
                             * np.stack((np.cos(angles), np.sin(angles)), axis=-1)[None]).reshape(-1, 2)
                safe = self._safe_offsets(candidate, observations, np.full(len(candidate), i))
                if np.any(safe):
                    choices = candidate[safe]
                    answer[i] = choices[np.argmin(np.sum((choices-action[i])**2, axis=1))]
                    good[i] = True
                    return True
            return False

        for i in np.flatnonzero(active & ~good & valid_interval):
            search(i, lower[i], upper[i], dense=self.turn_fallback)
        if self.turn_fallback:
            _, half = parent_sector(torch.from_numpy(np.asarray(observations, dtype=np.float32)),
                                    torch.from_numpy(np.asarray(roles, dtype=np.int64)))
            parent_lower, parent_upper = center-half.numpy(), center+half.numpy()
            for i in np.flatnonzero(active & ~good):
                previous = center[i] + _wrap(math.atan2(float(observations[i, -8]),
                                                       float(observations[i, -9]))-center[i])
                # The normal 30-degree wedge has been searched at 0.25-degree
                # and 5-cm resolution. Search the unchanged parent wedge in
                # ascending turn order, preserving all geometric constraints.
                angles = np.linspace(parent_lower[i], parent_upper[i],
                    max(2, int(math.ceil((parent_upper[i]-parent_lower[i])/math.radians(.5)))+1))
                order = np.argsort(np.abs(_wrap(angles-previous)), kind="stable")
                radii = np.linspace(self.radius_min, self.radius_max, 41)
                best = None
                for start in range(0, len(order), 12):
                    selected = angles[order[start:start+12]]
                    candidates = (radii[:, None, None] *
                        np.stack((np.cos(selected), np.sin(selected)), axis=-1)[None]).reshape(-1, 2)
                    safe = self._safe_offsets(candidates, observations, np.full(len(candidates), i))
                    if np.any(safe):
                        safe_points = candidates[safe]
                        safe_angles = np.tile(selected, len(radii))[safe]
                        turns = np.abs(_wrap(safe_angles-previous))
                        ranking = np.lexsort((np.sum((safe_points-action[i])**2, axis=1), turns))
                        best = (safe_points[ranking[0]], safe_angles[ranking[0]])
                        break
                if best is None:
                    # Do not end a rollout merely because a narrow safe pocket
                    # fell between the half-degree / 5-cm samples.
                    fine_angles = np.linspace(parent_lower[i], parent_upper[i],
                        max(2, int(math.ceil((parent_upper[i]-parent_lower[i])/math.radians(.1)))+1))
                    fine_radii = np.linspace(self.radius_min, self.radius_max, 81)
                    for start in range(0, len(fine_angles), 12):
                        selected = fine_angles[start:start+12]
                        candidates = (fine_radii[:, None, None] *
                            np.stack((np.cos(selected), np.sin(selected)), axis=-1)[None]).reshape(-1, 2)
                        safe = self._safe_offsets(candidates, observations, np.full(len(candidates), i))
                        if np.any(safe):
                            safe_points = candidates[safe]
                            safe_angles = np.tile(selected, len(fine_radii))[safe]
                            turns = np.abs(_wrap(safe_angles-previous))
                            ranking = np.lexsort((np.sum((safe_points-action[i])**2, axis=1), turns))
                            candidate_best = (safe_points[ranking[0]], safe_angles[ranking[0]])
                            if best is None or abs(_wrap(candidate_best[1]-previous)) < abs(_wrap(best[1]-previous)):
                                best = candidate_best
                    if best is None:
                        continue
                # Refine the first safe bearing around its half-degree grid
                # cell; the objective is minimum turn, then actor proximity.
                fine = np.linspace(max(parent_lower[i], best[1]-math.radians(.5)),
                                   min(parent_upper[i], best[1]+math.radians(.5)), 41)
                fine_radii = np.linspace(self.radius_min, self.radius_max, 81)
                fine_points = (fine_radii[:, None, None] *
                    np.stack((np.cos(fine), np.sin(fine)), axis=-1)[None]).reshape(-1, 2)
                fine_safe = self._safe_offsets(fine_points, observations, np.full(len(fine_points), i))
                if np.any(fine_safe):
                    safe_points = fine_points[fine_safe]
                    safe_angles = np.tile(fine, len(fine_radii))[fine_safe]
                    turns = np.abs(_wrap(safe_angles-previous))
                    ranking = np.lexsort((np.sum((safe_points-action[i])**2, axis=1), turns))
                    best = (safe_points[ranking[0]], safe_angles[ranking[0]])
                answer[i] = best[0]
                good[i] = True
            history = np.asarray(observations, dtype=np.float32)[:, -9:-7]
            has_history = np.asarray(observations, dtype=np.float32)[:, -7] > .5
            previous = np.arctan2(history[:, 1], history[:, 0])
            turns = np.degrees(np.abs(_wrap(np.arctan2(answer[:, 1], answer[:, 0])-previous)))
            actual_turn_deg = np.where(has_history & good, turns, 0.)
            relaxation_deg = np.maximum(0., actual_turn_deg-math.degrees(self.max_turn_rad))
        result = (answer.astype(np.float32), good)
        return (*result, dict(turn_deg=actual_turn_deg.tolist(),
                              relaxation_deg=relaxation_deg.tolist())) if return_details else result
