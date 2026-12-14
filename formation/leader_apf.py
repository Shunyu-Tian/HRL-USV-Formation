"""Map-aware artificial potential field for the non-learning mission leader.

The attractive field is a geodesic distance-to-goal potential. Its obstacle
repulsion is baked into the grid edge costs, avoiding the local minima of a
straight-line goal force around the Compact Lake islands. Other boats add a
short-range moving repulsive force. No LiDAR observation enters this policy.
"""

import heapq
import math

import numpy as np


class LeaderAPF:
    def __init__(self, geometry, goal, goal_radius=5.0, speed_cap=0.8,
                 hull_radius=0.8, static_clearance=0.8, resolution=0.65):
        self.geometry = geometry
        self.goal = np.asarray(goal, dtype=np.float64)
        self.goal_radius = float(goal_radius)
        self.speed_cap = float(speed_cap)
        self.resolution = float(resolution)
        if self.goal.shape != (2,) or not np.isfinite(self.goal).all():
            raise ValueError("Leader APF requires a finite two-dimensional goal")
        if not 0 < self.speed_cap <= 1 or not 0 < resolution <= 1:
            raise ValueError("Invalid APF speed cap or grid resolution")
        self.origin = -geometry.lake_radius_m
        self.axis = np.arange(self.origin, geometry.lake_radius_m + resolution, resolution)
        nx = len(self.axis)
        xx, yy = np.meshgrid(self.axis, self.axis, indexing="ij")
        points = np.column_stack((xx.ravel(), yy.ravel()))
        clearance = np.empty(len(points), dtype=np.float64)
        # Geometry's exact polygon-distance kernel is vectorized but quadratic
        # in point and edge count; chunking bounds peak memory use.
        for start in range(0, len(points), 128):
            end = start + 128
            clearance[start:end] = geometry.center_distances(points[start:end])
        self.clearance = clearance.reshape(nx, nx)
        self.free = self.clearance >= hull_radius + static_clearance
        goals = np.linalg.norm(points - self.goal, axis=1).reshape(nx, nx) <= self.goal_radius - 0.3
        self.potential = np.full((nx, nx), np.inf)
        heap = []
        for i, j in np.argwhere(self.free & goals):
            self.potential[i, j] = 0.0
            heapq.heappush(heap, (0.0, int(i), int(j)))
        if not heap:
            raise ValueError("No safe APF goal cells")
        neighbors = [(di, dj, math.hypot(di, dj) * resolution)
                     for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
        while heap:
            cost, i, j = heapq.heappop(heap)
            if cost > self.potential[i, j] + 1e-9:
                continue
            for di, dj, length in neighbors:
                a, b = i + di, j + dj
                if not 0 <= a < nx or not 0 <= b < nx or not self.free[a, b]:
                    continue
                if di and dj and not (self.free[i + di, j] and self.free[i, j + dj]):
                    continue
                # High potential beside shorelines makes the attraction seek
                # open water before the explicit local collision repulsion.
                margin = min(self.clearance[i, j], self.clearance[a, b])
                weight = 1.0 + 2.0 * math.exp(-max(0.0, margin - 1.6) / 1.5)
                candidate = cost + length * weight
                if candidate < self.potential[a, b]:
                    self.potential[a, b] = candidate
                    heapq.heappush(heap, (candidate, a, b))

    def _cell(self, position):
        idx = np.rint((np.asarray(position) - self.origin) / self.resolution).astype(int)
        return tuple(np.clip(idx, 0, len(self.axis) - 1))

    def reachable(self, position):
        return bool(np.isfinite(self.potential[self._cell(np.asarray(position))]))

    def reference(self, position, heading, other_positions=()):
        position = np.asarray(position, dtype=np.float64)
        if np.linalg.norm(position - self.goal) <= self.goal_radius:
            return np.array([0.0, 0.0], dtype=np.float32)
        i, j = self._cell(position)
        if not np.isfinite(self.potential[i, j]):
            # A wave or collision can nudge the hull into an occupied cell.
            nearby = [(a, b) for a in range(max(0, i - 3), min(len(self.axis), i + 4))
                      for b in range(max(0, j - 3), min(len(self.axis), j + 4))
                      if np.isfinite(self.potential[a, b])]
            if not nearby:
                return np.array([0.0, 0.0], dtype=np.float32)
            i, j = min(nearby, key=lambda cell: np.linalg.norm(
                position - np.array([self.axis[cell[0]], self.axis[cell[1]]])))
        start = (i, j)
        # Follow the negative geodesic potential gradient several cells ahead
        # so raster corners do not cause alternating yaw commands.
        for _ in range(5):
            candidates = [(a, b) for a in range(max(0, i - 1), min(len(self.axis), i + 2))
                          for b in range(max(0, j - 1), min(len(self.axis), j + 2))
                          if self.potential[a, b] < self.potential[i, j] - 1e-8]
            if not candidates:
                break
            i, j = min(candidates, key=lambda cell: self.potential[cell])
        lookahead = np.array([self.axis[i], self.axis[j]])
        if (i, j) == start:
            lookahead = self.goal
        attraction = lookahead - position
        norm = np.linalg.norm(attraction)
        attraction /= max(norm, 1e-6)
        repulsion = np.zeros(2)
        for other in np.asarray(other_positions, dtype=np.float64).reshape(-1, 2):
            delta = position - other
            distance = np.linalg.norm(delta)
            if 1e-4 < distance < 4.0:
                repulsion += 2.0 * (4.0 - distance) / 4.0 * delta / distance
        direction = attraction + repulsion
        if np.linalg.norm(direction) < 1e-6:
            direction = attraction
        desired = math.atan2(direction[1], direction[0])
        error = math.atan2(math.sin(desired - heading), math.cos(desired - heading))
        yaw = float(np.clip(1.25 * error, -0.45, 0.45))
        speed = self.speed_cap * max(0.0, 1.0 - abs(error) / 1.35)
        # Do not overshoot the 5 m mission acceptance disk.
        speed = min(speed, max(0.0, (np.linalg.norm(position - self.goal) - self.goal_radius) / 1.5))
        return np.array([speed, yaw], dtype=np.float32)
