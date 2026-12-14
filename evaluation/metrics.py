"""User-approved metre-valued parent error and 10 Hz three-point curvature.

Controllers, navigation, rewards, and historical metrics are not modified.
All baseline evaluation edges are fixed explicitly, with no AHC construction.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

FIXED_EDGES = ((1, 2), (1, 3), (2, 3), (2, 4), (3, 4))
VERSION = 'parent_distance_m_curvature_10hz_v2_no_fence_20261110'


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def curvature_three_points(points, minimum_segment_m=.001):
    """Unsigned circumcircle curvature; reject unresolved/duplicate chords."""
    a, b, c = np.asarray(points, dtype=float)
    ab, bc, ac = b-a, c-b, c-a
    lengths = np.stack([np.linalg.norm(v, axis=-1) for v in (ab, bc, ac)])
    valid = np.min(lengths, axis=0) >= minimum_segment_m
    twice_area = np.abs(ab[..., 0]*ac[..., 1]-ab[..., 1]*ac[..., 0])
    values = np.full(np.shape(valid), np.nan)
    np.divide(2*twice_area, np.prod(lengths, axis=0), out=values, where=valid)
    return values, valid


class PilotMetrics:
    def __init__(self, mission, initial_frame, *, dynamic=False, live_path=None, sample_path=None):
        self.cfg, self.dynamic = mission, dynamic
        self.first = initial_frame.snapshot.positions.copy()
        self.last = self.first.copy()
        self.initial_time = float(initial_frame.time_s)
        self.last_time = self.initial_time
        self.elapsed = self.integral = 0.
        self.path = np.zeros(4)
        self.min_static = self.min_pair = float('inf')
        self.native_contact = self.disk_collision = self.success = False
        self.completion_time = None
        self.topology = SimpleNamespace(edges=FIXED_EDGES)
        self.topology_changes = 0
        self.set_topology(initial_frame)
        self.sample_index = 0
        self.sample_points = []
        self.curvature_sum = np.zeros(4)
        self.curvature_count = np.zeros(4, dtype=int)
        self.curvature_invalid = np.zeros(4, dtype=int)
        self.live_path = Path(live_path) if live_path else None
        self.sample_path = Path(sample_path) if sample_path else None
        self.next_live = 0.
        self._check(initial_frame)
        self._sample(self.initial_time, self.first)

    def error(self, positions):
        p = np.asarray(positions)
        return float(np.mean([abs(np.linalg.norm(p[j-1]-p[i-1])-self.cfg['nominal_spacing_m'])
                              for i, j in self.topology.edges]))

    def set_topology(self, frame, topology=None):
        if self.dynamic:
            if topology is None:
                from formation.topology import reconstruct
                topology = reconstruct(frame.snapshot.positions)
            if tuple(self.topology.edges) != tuple(topology.edges):
                self.topology_changes += 1
            self.topology = topology
        self.previous_error = self.error(frame.snapshot.positions)

    def _check(self, frame):
        p = frame.snapshot.positions
        self.min_static = min(self.min_static, float(np.min(frame.obstacle_distances)-self.cfg['hull_radius_m']))
        pair = np.linalg.norm(p[:, None]-p[None, :], axis=-1)
        np.fill_diagonal(pair, np.inf)
        self.min_pair = min(self.min_pair, float(pair.min()-2*self.cfg['hull_radius_m']))
        self.native_contact |= bool(np.any(frame.contacts))
        self.disk_collision |= bool(min(self.min_static, self.min_pair) <= 0)
        self.success = bool(np.all(np.linalg.norm(p-self.cfg['goal_xy'], axis=1) <= self.cfg['goal_radius_m'])
                            and not self.collision)
        if self.success and self.completion_time is None:
            self.completion_time = float(frame.time_s-self.initial_time)

    @property
    def collision(self):
        return self.native_contact or self.disk_collision

    def _sample(self, time_s, positions):
        self.sample_points.append(np.asarray(positions).copy())
        self.sample_points = self.sample_points[-3:]
        curvature, valid = np.full(4, np.nan), np.zeros(4, dtype=bool)
        if len(self.sample_points) == 3:
            curvature, valid = curvature_three_points(self.sample_points)
            self.curvature_sum[valid] += curvature[valid]
            self.curvature_count += valid
            self.curvature_invalid += ~valid
        if self.sample_path:
            row = dict(time_s=float(time_s-self.initial_time), positions=np.asarray(positions).tolist(),
                       curvature_per_m=[float(x) if ok else None for x, ok in zip(curvature, valid)],
                       curvature_window_center_s=float(time_s-self.initial_time-.1) if len(self.sample_points)==3 else None,
                       evaluation_edges=self.topology.edges)
            with self.sample_path.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(row, allow_nan=False)+'\n')
        self.sample_index += 1

    def update(self, frame):
        now = float(frame.time_s)
        dt = now-self.last_time
        if dt <= 0:
            raise ValueError('Strictly increasing physics timestamps required')
        p = frame.snapshot.positions
        current_error = self.error(p)
        self.integral += .5*(self.previous_error+current_error)*dt
        self.elapsed += dt
        self.path += np.linalg.norm(p-self.last, axis=1)
        # Physical samples contain all exact 0.1 s grid points. Interpolation
        # also handles valid coarser native wrappers without inventing an end point.
        while self.initial_time+self.sample_index*.1 <= now+1e-9:
            sample_time = self.initial_time+self.sample_index*.1
            alpha = np.clip((sample_time-self.last_time)/dt, 0, 1)
            self._sample(sample_time, self.last+alpha*(p-self.last))
        self.previous_error, self.last, self.last_time = current_error, p.copy(), now
        self._check(frame)
        if self.live_path and self.elapsed >= self.next_live:
            write_json(self.live_path, dict(simulated_seconds=self.elapsed, positions=p.tolist(),
                       formation_error_m=current_error, collision=self.collision, success=self.success))
            self.next_live = self.elapsed+10

    def result(self):
        jf = self.integral/max(self.elapsed, 1e-10)
        per_boat = [float(s/n) if n else None for s, n in zip(self.curvature_sum, self.curvature_count)]
        curvature = float(np.mean(per_boat)) if all(x is not None for x in per_boat) else None
        return dict(success=self.success, success_arrival=self.success,
                    success_spec=bool(self.success and min(self.min_static, self.min_pair)>=self.cfg['clearance_m']
                                      and jf<=self.cfg.get('formation_task_tolerance_m', 1.)),
                    collision=self.collision, native_contact=self.native_contact,
                    disk_collision=self.disk_collision, simulated_seconds=self.elapsed,
                    completion_time_s=self.completion_time,
                    formation_error_time_average_m=jf,
                    min_static_hull_clearance_m=self.min_static,
                    min_intervehicle_hull_clearance_m=self.min_pair,
                    minimum_hull_clearance_m=min(self.min_static, self.min_pair),
                    path_lengths_m=self.path.tolist(), mean_boat_path_length_m=float(self.path.mean()),
                    mean_trajectory_curvature_per_m=curvature, boat_curvatures_per_m=per_boat,
                    curvature_valid_windows=self.curvature_count.tolist(),
                    curvature_invalid_windows=self.curvature_invalid.tolist(),
                    curvature_sample_points=self.sample_index, topology_changes=self.topology_changes,
                    evaluation_graph='actual_AHC' if self.dynamic else 'fixed_five_edges', metric_version=VERSION)
