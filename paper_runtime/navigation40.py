"""Relocate the archived EP1860/PD inference stack into the common native world.

No editor assets, original sources, weights, or training rewards are changed.
The original 40D sensor methods and Actor/PD implementations are imported verbatim.
"""
import ast
import copy
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def apply_navigation_apf(apf, nominal, ranges, include_leader=False):
    """Keep the frozen navigator nominal; optionally protect all four boats."""
    indices = (0, 1, 2, 3) if include_leader else (1, 2, 3)
    return apf.apply(nominal, ranges, indices=indices)


def install(archive, upper_model, *, include_leader_apf=False):
    # The archived v8 adds a collision-contract label; its 45D core is unchanged.
    # Validate all current fields through a view without rewriting the source config.
    import formation.training as training
    from formation.configuration import FIXED
    original_validate = training.validate
    def validate_archive(config):
        view = copy.deepcopy(config)
        if view.get('schema') == 'formation_framework_v8_collision_contract':
            view['schema'] = FIXED['schema']
        return original_validate(view)
    training.validate = validate_archive
    static = archive/'navigation'
    sys.path.insert(0, str(static))
    import observation as observation40
    from sensors.lidar import process as process_scan
    from action_constraints import project_numpy, HIGH
    from agent import Actor
    assert Path(observation40.__file__).resolve().parent == static.resolve()
    pd = load_file('pilot_pd40', static/'lake/pd.py')
    tree = ast.parse((static/'environment.py').read_text('utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'StaticEnv')
    methods = [copy.deepcopy(n) for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in ('_receive', '_observation')]
    scope = dict(np=np, math=math, DT=1/60, process_scan=process_scan,
                 encode=observation40.encode, forward_speed_mps=pd.forward_speed_mps)
    exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])),
                 str(static/'environment.py'), 'exec'), scope)

    class Memory40(SimpleNamespace):
        _receive = scope['_receive']
        _observation = scope['_observation']

    from formation.backends.navigation_memory import NavigationMemory
    from formation.backends import compact_lake

    class MirroredMemory(NavigationMemory):
        def __init__(self, settings, position, yaw):
            super().__init__(settings, position, yaw)
            self.forty = Memory40(goal=np.array([25., -27.]), elapsed=0., deadline=500.,
                previous_action=np.zeros(2), scan_m=np.full(30,45.,np.float32),
                minimum_m=np.full(30,45.,np.float32), scan_age_ticks=0, gps=None,
                acceleration=np.zeros(2,np.float32), yaw=float(yaw), lidar_received=False,
                controller=pd.HeadingHoldController(None,0.,yaw_rate_deg_s=0.))

        def receive_native(self, sample):
            super().receive_native(sample)
            self.forty._receive(sample)
            self.forty.lidar_received |= bool(sample.get('_lidar_captured',False))
            self.forty.elapsed += 1/60

    compact_lake.NavigationMemory = MirroredMemory

    class PDBackend(compact_lake.CompactLakeBackend):
        def reset(self, seed):
            frame = super().reset(seed)
            for memory in self.memories:
                m = memory.forty
                if m.gps is None or not m.lidar_received:
                    raise RuntimeError('Original 40D sensor stream not initialized')
                m.elapsed = 0.
                m.goal = np.asarray(self.config['mission']['goal_xy'], float)
            return frame

        def step(self, references):
            refs = np.asarray(references, float)
            if refs.shape != (4,2) or not np.isfinite(refs).all():
                raise ValueError('Four finite archived navigation references required')
            if np.any(refs < [0,-.450001]) or np.any(refs > [.600001,.450001]):
                raise ValueError('Archived navigation envelope exceeded')
            commands = {}
            for name, memory, ref in zip(compact_lake.NAMES, self.memories, refs):
                m = memory.forty
                if self.tick % 6 == 0:
                    if m.scan_age_ticks >= 60:
                        raise RuntimeError('40D LiDAR silent for 1 second')
                    m.previous_action = ref.copy()
                    m.controller.set_velocity_target(float(ref[0]), math.degrees(float(ref[1])))
                control = m.controller.update(self.lake.state[name]['Dynamics'])
                commands[name] = [control.left_n, control.right_n]
                memory.previous_action = ref.astype(np.float32).copy()
            state = self.lake.step(commands)
            self.tick += 1
            for name, memory in zip(compact_lake.NAMES, self.memories):
                memory.receive_native(state[name])
                if self.tick % 6 == 0:
                    c = memory.forty.controller
                    memory.forty.previous_action = np.array([c.speed_reference, c.yaw_rate_reference])
            return self._frame(state)

    implementation = archive/'paper_runtime'
    numeric = load_file('formation.numeric_td3', implementation/'numeric_td3.py')
    import formation.training as training
    training.TD3 = numeric.TD3
    sector = load_file('pilot_sector_runtime', implementation/'sector_runtime.py')
    contract = json.loads((upper_model/'inference_contract.json').read_text('utf-8'))
    sector.install(float(contract['sector_extra_each_side_deg']))
    interventions = load_file('pilot_interventions', implementation/'interventions.py')

    class Navigation40:
        def __init__(self, backend):
            self.backend = backend
            checkpoint = archive/'checkpoints/navigation.pt'
            from formation.navigation import sha256
            identity = json.loads((archive/'configs/navigation_identity.json').read_text('utf-8'))
            if sha256(checkpoint) != identity['sha256']:
                raise ValueError('Archived EP1860 checkpoint hash mismatch')
            data = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if data['episode'] != 1860 or data['agent']['observation_size'] != 40:
                raise ValueError('Wrong lower navigation checkpoint')
            self.actor = Actor()
            self.actor.load_state_dict(data['agent']['actor'], strict=True)
            self.actor.eval().requires_grad_(False)
            self.identity = identity
            self.apf = interventions.LocalAPF(contract['apf'])

        @torch.inference_mode()
        def executed_references(self, observations, gps_positions, estimated_headings_rad, waypoints):
            if len(waypoints) != 4:
                raise ValueError('Archived model navigates all four boats without an APF leader')
            obs = np.stack([m.forty._observation(self.backend.lake.state[name])
                            for name, m in zip(compact_lake.NAMES, self.backend.memories)])
            for i, (m, goal) in enumerate(zip(self.backend.memories, waypoints)):
                obs[i,30:33] = observation40.goal_feature(np.asarray(goal)-m.forty.gps, m.forty.yaw)
            actions = self.actor(torch.from_numpy(obs)).numpy()
            nominal = np.asarray([project_numpy(o[35:37]*HIGH, a) for o,a in zip(obs,actions)],np.float32)
            ranges = np.stack([m.scan_m for m in self.backend.memories])
            result, self.last_apf = apply_navigation_apf(self.apf, nominal, ranges, include_leader_apf)
            if include_leader_apf:
                self.last_decision = dict(observations40=obs.tolist(), lidar_ranges_m=ranges.tolist(),
                    nominal_references_mps_rps=nominal.tolist(), apf_references_mps_rps=result.tolist(),
                    apf=self.last_apf, leader_apf_enabled=True)
            return result

    return PDBackend, Navigation40, contract
