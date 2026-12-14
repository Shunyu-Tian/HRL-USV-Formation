"""Bind the preserved four controllers to the authenticated December map bundle."""
import copy
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__import__('os').environ.get('HOLOOCEAN_FLEET_PACKAGE', str(ROOT/'simulator_package')))
ARCHIVE = ROOT


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def install(scene_id, output):
    import project_paths as paths
    from lake import config as lake
    from lake.pid import HeadingHoldController
    from formation.backends import compact_lake as backend
    from formation.backends.compact_geometry import CompactLakeGeometry
    from scipy.spatial import cKDTree
    import traffic.fast_session as fast

    scene = next(s for s in json.loads((ROOT/'scenes/fleet_maps.json').read_text('utf-8')) if s['id'] == scene_id)
    paths.SIMULATOR_ROOT = PACKAGE/'simulator/Windows'
    paths.SIMULATOR_EXE = paths.SIMULATOR_ROOT/'Holodeck/Binaries/Win64/Holodeck.exe'
    lake.MAP = scene['map']
    geometry_path = ROOT/'scenes'/f"{scene['map'].rsplit('/',1)[-1]}_geometry.json"
    definitions = json.loads(geometry_path.read_text('utf-8'))
    assert definitions['map'] == scene['map']
    identity = dict(binary=str(paths.SIMULATOR_EXE), sha256=digest(paths.SIMULATOR_EXE),
                    build_id='windows-fleet-maps-20261201', map=scene['map'],
                    map_sha256=scene['source_sha256'], manifest=str(ROOT/'scenes/fleet_maps.json'),
                    runtime_kind='packaged_win64_game', registry_sha256=digest(ROOT/'scenes/fleet_maps.json'))
    fast.native_engine_identity = lambda: copy.deepcopy(identity)
    backend.native_engine_identity = fast.native_engine_identity

    class SceneGeometry(CompactLakeGeometry):
        def __init__(self):
            self.path, self.sha256 = geometry_path, digest(geometry_path)
            self.polygons = tuple(np.asarray(p, float) for p in definitions['obstacles'])
            self.names = tuple(f'static_{i+1}' for i in range(len(self.polygons)))
            starts, ends, self.slices = [], [], []
            for p in self.polygons:
                if np.array_equal(p[0], p[-1]):
                    p = p[:-1]
                q = np.roll(p, -1, axis=0)
                keep = np.linalg.norm(q-p, axis=1) > 1e-10
                begin = len(starts)
                starts.extend(p[keep]); ends.extend(q[keep])
                self.slices.append(slice(begin, len(starts)))
            self.starts, self.ends = np.array(starts), np.array(ends)
            self.edges = self.ends-self.starts
            self.edge_squared = np.einsum('ij,ij->i', self.edges, self.edges)
            self.edge_midpoints = (self.starts+self.ends)/2
            self.max_half_edge_length = float(np.sqrt(self.edge_squared).max()/2)
            self.edge_tree = cKDTree(self.edge_midpoints)
            self.bounds = tuple((self.starts[s].min(axis=0), self.starts[s].max(axis=0)) for s in self.slices)
            self.lake_radius_m = float('inf')

    spec = importlib.util.spec_from_file_location('benchmark_fleet_routes', ROOT/'scenes/fleet_traffic.py')
    routes_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(routes_module)

    class SceneSession(backend.CompactFormationSession):
        def __init__(self, *args, **kwargs):
            self.npc_active = False
            self.npc_followers, self.npc_controllers = {}, {}
            super().__init__(*args, **kwargs)

        def _scenario(self):
            scenario = super()._scenario()
            scenario['world'] = scene['map'].rsplit('/', 1)[-1]
            prototype = scenario['agents'][0]
            for route in scene['traffic']:
                a = copy.deepcopy(prototype)
                x, y, yaw = route['pose']
                a.update(agent_name=route['name'], location=[x,y,-lake.DRAFT], rotation=[0,0,math.degrees(yaw)])
                a['sensors'] = [s for s in a['sensors'] if s['sensor_name'] in ('Dynamics','Collision')]
                scenario['agents'].append(a)
            return scenario

        def reset_npcs(self):
            self.npc_active = False
            self.npc_followers = {r['name']: routes_module.RouteFollower(r) for r in scene['traffic']}
            self.npc_controllers = {r['name']: HeadingHoldController(math.degrees(r['pose'][2]), 0.) for r in scene['traffic']}
            for r in scene['traffic']:
                x,y,yaw = r['pose']
                self.env.agents[r['name']].teleport([x,y,-lake.DRAFT], [0,0,math.degrees(yaw)])
            if scene['traffic']:
                self.step({})
            for r in scene['traffic']:
                x,y,yaw = r['pose']
                self.env.agents[r['name']].set_physics_state([x,y,-lake.DRAFT], [0,0,math.degrees(yaw)], [0.]*3, [0.]*3)

        def step(self, actions=None):
            actions = dict(actions or {})
            if self.npc_active:
                for name, follower in self.npc_followers.items():
                    dynamics = self.state[name]['Dynamics']
                    control = self.npc_controllers[name]
                    control.heading_deg, control.speed_mps = follower.reference(dynamics)
                    command = control.update(dynamics)
                    actions[name] = [command.left_n, command.right_n]
            return super().step(actions)

    original_init = backend.CompactLakeBackend.__init__
    original_reset = backend.CompactLakeBackend.reset
    original_frame = backend.CompactLakeBackend._frame
    original_close = backend.CompactLakeBackend.close
    output = Path(output)

    def init(self, *args, **kwargs):
        kwargs.update(session_factory=SceneSession, geometry=SceneGeometry())
        original_init(self, *args, **kwargs)
        self.identity.update(scene_id=scene_id, traffic_routes=scene['traffic'],
                             static_distance_scope='scene_exported_obstacle_polygons_only_no_virtual_boundary')
        self._trace = None
        self._episode_counter = 0

    def open_session(self):
        if self.lake is None:
            self.lake = self.session_factory(self.poses, waves=float(self.config['mission']['waves']),
                lidar=True, camera=False, single_boat=False, traffic_boats=(), headless=True).__enter__()
            log = self.lake.log_path.read_text('utf-8', errors='replace')
            assert f"LoadMap({scene['map']})" in log, 'Actual native map load mismatch'
        else:
            self.lake.npc_active = False
            self.lake.reset()
        assert set(self.lake.env.agents) == set(backend.NAMES) | {r['name'] for r in scene['traffic']}
        self.lake.reset_npcs()

    def trace_frame(self, frame):
        npc_states = {r['name']: np.asarray(self.lake.state[r['name']]['Dynamics']).tolist() for r in scene['traffic']}
        self._trace.write(json.dumps(dict(time_s=frame.time_s, positions=frame.snapshot.positions.tolist(),
            headings_rad=frame.snapshot.headings.tolist(), npc_states=npc_states,
            static_center_distances_m=frame.obstacle_distances.tolist(), contacts=frame.contacts.tolist()), allow_nan=False)+'\n')

    def frame(self, state):
        value = original_frame(self, state)
        if self.ready and self._trace is not None:
            trace_frame(self, value)
        return value

    def reset(self, seed):
        if self._trace is not None:
            self._trace.close(); self._trace = None
        value = original_reset(self, seed)
        for r in scene['traffic']:
            actual = np.asarray(self.lake.state[r['name']]['Dynamics'])[6:8]
            assert np.linalg.norm(actual-np.asarray(r['pose'][:2])) < .05, f"NPC spawn mismatch: {r['name']} {actual}"
            assert not np.any(self.lake.state[r['name']]['Collision']), f"NPC initially in contact: {r['name']}"
        self._episode_counter += 1
        self._trace = gzip.open(output/f'positions60hz_ep_{self._episode_counter:04d}.jsonl.gz', 'wt', encoding='utf-8', compresslevel=3)
        self.lake.npc_active = True
        trace_frame(self, value)
        return value

    def close(self):
        if self._trace is not None:
            self._trace.close(); self._trace = None
        return original_close(self)

    backend.CompactLakeBackend.__init__ = init
    backend.CompactLakeBackend._open = open_session
    backend.CompactLakeBackend._frame = frame
    backend.CompactLakeBackend.reset = reset
    backend.CompactLakeBackend.close = close
    return scene
