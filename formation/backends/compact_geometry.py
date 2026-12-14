"""Static Compact Lake obstacle distances in the navigation/client XY frame.

The nine closed polygons come from the project's map-geometry export.
There is no synthetic circular boundary. Native contact remains authoritative
for shoreline surfaces absent from this exported polygon set.
Other boats are deliberately excluded; the reward computes pair distances.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
try:
    from scipy.spatial import cKDTree
except ImportError:  # Portable fallback; bundled training runtime has SciPy.
    cKDTree = None

from lake import config as lake_config


GEOMETRY_FILE = Path(__file__).resolve().parents[3] / "src/data/map_geometry.json"


class CompactLakeGeometry:
    def __init__(self, path=GEOMETRY_FILE):
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        definitions = json.loads(raw)
        if len(definitions) != 9:
            raise ValueError("Compact Lake geometry must contain nine static obstacle polygons")
        self.names = tuple(item["name"] for item in definitions)
        self.polygons = tuple(np.asarray(item["points"], dtype=np.float64) for item in definitions)
        if any(p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all()
               for p in self.polygons):
            raise ValueError("Invalid static obstacle polygon")
        self.slices = []
        starts, ends = [], []
        for poly in self.polygons:
            # The exported rings include a repeated closing vertex.
            if np.array_equal(poly[0], poly[-1]):
                poly = poly[:-1]
            next_points = np.roll(poly, -1, axis=0)
            keep = np.linalg.norm(next_points - poly, axis=1) > 1e-10
            start = len(starts)
            starts.extend(poly[keep])
            ends.extend(next_points[keep])
            self.slices.append(slice(start, len(starts)))
        self.starts = np.asarray(starts)
        self.ends = np.asarray(ends)
        edges = self.ends - self.starts
        squared = np.einsum("ij,ij->i", edges, edges)
        if np.any(squared <= 0):
            raise ValueError("Static polygon has a zero-length edge")
        self.edges = edges
        self.edge_squared = squared
        self.edge_midpoints = (self.starts + self.ends) / 2
        self.max_half_edge_length = float(np.sqrt(squared).max() / 2)
        self.edge_tree = cKDTree(self.edge_midpoints) if cKDTree is not None else None
        self.bounds = tuple((self.starts[sl].min(axis=0), self.starts[sl].max(axis=0))
                            for sl in self.slices)
        self.lake_radius_m = float(lake_config.LAKE_RADIUS)

    def safe_mask(self, positions, clearance):
        """Exact polygon/basin clearance test, accelerated by nearby-edge lookup.

        Any edge within ``clearance`` of a point has its midpoint within
        clearance plus half the longest edge, so the spatial query cannot
        skip a relevant edge. Interior polygon checks remain exact.
        """
        p = np.asarray(positions, dtype=np.float64)
        if (p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all()
                or not np.isfinite(clearance) or clearance <= 0):
            raise ValueError("Expected finite (n,2) positions and positive clearance")
        if self.edge_tree is None:
            return self.center_distances(p) >= clearance
        safe = np.ones(len(p), dtype=bool)
        active = np.flatnonzero(safe)
        if not len(active):
            return safe
        nearby = self.edge_tree.query_ball_point(
            p[active], clearance + self.max_half_edge_length + 1e-9)
        counts = np.fromiter((len(row) for row in nearby), dtype=np.int64, count=len(active))
        if counts.sum():
            edge_ids = np.concatenate([np.asarray(row, dtype=np.int64) for row in nearby if row])
            point_ids = np.repeat(active, counts)
            delta = p[point_ids] - self.starts[edge_ids]
            fraction = np.clip(np.einsum("ij,ij->i", delta, self.edges[edge_ids])
                               / self.edge_squared[edge_ids], 0., 1.)
            nearest = self.starts[edge_ids] + fraction[:, None] * self.edges[edge_ids]
            too_close = np.einsum("ij,ij->i", p[point_ids]-nearest, p[point_ids]-nearest) < clearance**2
            safe[point_ids[too_close]] = False
        # A point deep inside a polygon may be far from every boundary edge.
        # Restrict the ray-crossing calculation to each polygon's bounds.
        for sl, (lower, upper) in zip(self.slices, self.bounds):
            inside_box = np.flatnonzero(safe & np.all((p >= lower) & (p <= upper), axis=1))
            if not len(inside_box):
                continue
            a, b = self.starts[sl], self.ends[sl]
            x, y = p[inside_box, 0, None], p[inside_box, 1, None]
            crossings = ((a[:, 1] > y) != (b[:, 1] > y)) & (
                x < (b[:, 0]-a[:, 0]) * (y-a[:, 1]) /
                np.where(b[:, 1] == a[:, 1], 1., b[:, 1]-a[:, 1]) + a[:, 0])
            safe[inside_box[np.count_nonzero(crossings, axis=1) % 2 == 1]] = False
        return safe

    def center_distances(self, positions):
        """Center-to-exported-obstacle distance; no virtual operating circle."""
        p = np.asarray(positions, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
            raise ValueError("Expected finite (n,2) client-frame positions")
        difference = p[:, None, :] - self.starts[None, :, :]
        fraction = np.clip(np.einsum("nij,ij->ni", difference, self.edges)
                           / self.edge_squared[None, :], 0.0, 1.0)
        closest = self.starts[None, :, :] + fraction[:, :, None] * self.edges[None, :, :]
        distances = np.linalg.norm(p[:, None, :] - closest, axis=2).min(axis=1)
        for sl in self.slices:
            a, b = self.starts[sl], self.ends[sl]
            x, y = p[:, 0, None], p[:, 1, None]
            crossings = ((a[:, 1] > y) != (b[:, 1] > y)) & (
                x < (b[:, 0] - a[:, 0]) * (y - a[:, 1]) /
                np.where(b[:, 1] == a[:, 1], 1.0, b[:, 1] - a[:, 1]) + a[:, 0]
            )
            distances[np.count_nonzero(crossings, axis=1) % 2 == 1] = 0.0
        return distances
