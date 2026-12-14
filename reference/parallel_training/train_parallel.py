"""Train or resume the upper TD3 with a fixed episode budget.

The archived reward, TD3 update, navigation, APF and waypoint implementations
are retained. The isolated actor/critic use fixed neural feature scales,
smaller output initialization and lower learning rates.
"""
from pathlib import Path
from copy import deepcopy
import os
import sys
import json
import time
import random
import hashlib
import traceback
import queue
import multiprocessing as mp

os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
HERE = Path(__file__).resolve().parent
RUN = HERE / 'run'
BASE = HERE.parent


def bootstrap():
    import subprocess
    if not Path('F:/UE_5.3').exists() and Path('E:/HoloOceanWorkstation_20261020/F/UE_5.3').exists():
        subprocess.run(['subst', 'F:', r'E:\HoloOceanWorkstation_20261020\F'], check=True, capture_output=True)
    cuda = Path('E:/HoloOceanWorkstation_20261020/F/HoloOcean_Workstation/cuda_site_packages')
    if cuda.exists():
        sys.path.insert(0, str(cuda))
    sys.path.insert(0, str(BASE / 'formation_four_maps_20261101'))
    import evaluate_native as ev
    ev.ROOT = HERE / 'map_bundle'
    ev.MAPS = read(ev.ROOT / 'maps.json')
    assert ev.MAPS['training_id']=='00_main_training'
    assert len(ev.MAPS['scenes'])==1 and ev.MAPS['scenes'][0]['id']=='00_main_training'
    assert ev.MAPS['scenes'][0]['role']=='training'
    from interventions import configure_sector
    ev.APF = read(HERE / 'protocol.json')['apf']
    configure_sector(0., ev.APF)
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(HERE))
    from regional_quality import regional_quality, motion_quality
    from numeric_runtime import install
    install()
    from sector_runtime import install as install_sector
    install_sector(float(read(HERE / 'protocol.json')['sector_extra_deg']))
    return ev


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', 'utf-8')
    for attempt in range(30):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(.05)


def append(path, value):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp():
    from datetime import datetime, timezone, timedelta
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def check_sources(protocol):
    for relative, expected in protocol.get('run_files_sha256', {}).items():
        assert sha(HERE / relative) == expected, relative
    for relative, expected in protocol['source_sha256'].items():
        assert sha(BASE / relative) == expected, relative
    for relative, expected in protocol['data_files_sha256'].items():
        assert sha(HERE / relative) == expected, relative
    for relative, expected in protocol['map_snapshot']['mesh_dependencies'].items():
        assert sha(Path('F:/holoocean/engine/Content') / relative) == expected, relative


class EmptyLocalReplay:
    # Transitions are delivered to the single learner; collectors never update.
    size = 0


def collector(wid, commands, data, shared, shared_lock, policy_version,
              global_steps, stopping, protocol):
    backend = None
    try:
        import psutil
        psutil.Process().cpu_affinity(protocol['cpu_lanes'][wid])
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        ev = bootstrap()
        import numpy as np
        import torch
        from interventions import LocalAPF
        from runtime_support import tensor_hash
        from mission_route import MissionRoute
        import simulation
        out = RUN / f'worker_{wid}'
        out.mkdir(parents=True, exist_ok=True)
        simulation.SESSION_LOG_ROOT = out / 'native_logs'
        ev.OUT = out
        conf = read(HERE / 'config.json')
        current_scene = None
        local_version = -1
        measure = route = trainer = nav = apf = None
        apf_stats = None
        lower_rows = None

        def sync():
            nonlocal local_version
            with shared_lock:
                v = policy_version.value
                if v != local_version:
                    trainer.agent.actor.load_state_dict(shared)
                    local_version = v

        def make(scene):
            nonlocal backend, trainer, nav, apf, current_scene, local_version
            if backend is not None:
                backend.close()
            cfg = deepcopy(conf)
            cfg['mission']['goal_xy'] = scene['goal']
            cfg['mission']['initial_poses'] = scene['initial_poses']
            ev.MapSession.scene = scene
            identity = ev.install_map(scene)
            ev.common.compact_lake.MODEL_DIR = ev.common.REPO / 'formation_project/models/navigation'
            backend = ev.MapBackend(cfg, 'nonleader', geometry=ev.common.StaticGeometry(HERE / 'map_bundle' / scene['geometry_file']))
            backend.scene = scene
            backend.cpu_group = 0  # Already pinned to this worker's disjoint lane.
            backend.identity.update(runtime=identity, boundary_model='native_waterline_polygon')
            backend.configure('D', dict(leader='EP1860_PD', pd_boats=[0, 1, 2, 3]))
            nav = ev.common.MatchedNavigation(backend, ev.common.REPO / 'formation_project/models/navigation')
            trainer = ev.common.StageTrainer(cfg, 'nonleader', nav, backend, 'cpu')
            assert trainer.agent.__class__.__module__ == 'formation.numeric_td3'
            trainer.replay = EmptyLocalReplay()
            trainer.agent.actor.requires_grad_(False)
            apf = LocalAPF(ev.APF)
            nominal_nav = nav.executed_references
            physics_step = backend.step

            def navigate(*args):
                nominal = nominal_nav(*args)
                refs, details = apf.apply(nominal, trainer.env.frame.snapshot.lidar)
                nav.policy_references = refs.copy()
                apf_stats['calls'] += 1
                apf_stats['changed_boats'] += sum(x['intervened'] for x in details)
                apf_stats['emergencies'] += sum(x['emergency'] for x in details)
                apf_stats['guard_raised_boats'] += sum(x.get('speed_guard_raised',False) for x in details)
                apf_stats['guard_speed_delta_sum'] += sum(x.get('guarded_apf_speed_mps',0.)-x.get('original_apf_speed_mps',0.) for x in details)
                if lower_rows is not None:
                    lower_rows.append(dict(time_s=backend.tick / 60, nominal=nominal.tolist(), executed=refs.tolist(), apf=details))
                return refs

            def step(refs):
                frame = physics_step(refs)
                assert np.array_equal(backend.last_references[1:], refs[1:])
                if measure is not None:
                    traffic = backend.traffic_positions()
                    measure.physics(frame.time_s, frame.snapshot.positions, frame.obstacle_distances, frame.contacts, traffic)
                    if route is not None:
                        route.observe(frame.time_s, frame.snapshot.positions)
                    if backend.tick % 6 == 0:
                        measure.sample(frame.time_s, frame.snapshot.positions, trainer.env.current.topology.parents,
                                       frame.snapshot.headings, traffic)
                return frame

            nav.executed_references = navigate
            backend.step = step
            current_scene = scene['id']
            local_version = -1
            sync()

        lower_hash = None
        while not stopping.is_set():
            job = commands.get()
            if job is None:
                break
            assert job['map_id']=='00_main_training', 'Evaluation maps cannot enter this learner'
            scene = next(s for s in ev.MAPS['scenes'] if s['id'] == job['map_id'])
            if current_scene != scene['id']:
                make(scene)
                this_lower = tensor_hash(nav.dynamic.actor)
                assert lower_hash is None or lower_hash == this_lower
                lower_hash = this_lower
            sync()
            start_version = local_version
            assert all(not p.requires_grad for p in nav.dynamic.actor.parameters())
            trainer.rng = np.random.default_rng(job['seed'] + 17)
            trainer.steps = global_steps.value
            backend.poses = np.asarray(job['poses'], dtype=float)
            apf.reset()
            apf_stats = dict(calls=0, changed_boats=0, emergencies=0, guard_raised_boats=0, guard_speed_delta_sum=0.)
            measure = ev.EpisodeMetrics(scene['goal'])
            route = MissionRoute(scene['gates'], scene['goal']) if scene['gates'] else None
            pending = []
            reward_rows=[]
            train = job['kind'] == 'train'
            lower_rows = None if train else []
            upper_rows = []
            decision_rows = []
            previous_act = trainer.act
            previous_reset = trainer.env.reset

            def act(state, explore=True):
                if train and trainer.env.steps % protocol['policy_sync_steps'] == 0:
                    sync()
                trainer.steps = global_steps.value
                actions = previous_act(state, explore)
                if not train:
                    from formation.waypoints import parent_sector
                    center, half = parent_sector(torch.as_tensor(state.nonleaders), torch.as_tensor(state.roles))
                    raw = trainer.agent.select(state.nonleaders, state.roles)
                    upper_rows.append(dict(time_s=trainer.env.frame.time_s,
                        positions=trainer.env.frame.snapshot.positions.tolist(),
                        parents=state.topology.parents, roles=state.roles.tolist(),
                        requested_relative=raw.tolist(),
                        executed_relative=(actions[1:]-trainer.env.frame.snapshot.positions[1:]).tolist(),
                        sector_center_rad=center.tolist(), sector_half_width_rad=half.tolist()))
                return actions

            def reset(seed):
                state = previous_reset(seed)
                frame = trainer.env.frame
                measure.physics(frame.time_s, frame.snapshot.positions, frame.obstacle_distances,
                                frame.contacts, backend.traffic_positions())
                measure.sample(frame.time_s, frame.snapshot.positions, state.topology.parents,
                               frame.snapshot.headings, backend.traffic_positions())
                if route is not None:
                    route.observe(frame.time_s, frame.snapshot.positions)
                return state

            def flush():
                if pending:
                    data.put(dict(type='transitions', worker=wid, episode_id=job['episode_id'],
                                  policy_version=local_version, cycles=pending.copy()))
                    pending.clear()

            def remember(before, actions, after, info):
                expected=sum(info['terms'].values())
                assert np.allclose(info['reward'],expected,atol=2e-4)
                reward_rows.append({k:float(np.mean(v[1:])) for k,v in info['terms'].items()})
                pending.append((before.nonleaders.copy(), before.roles.copy(),
                                np.asarray(info['relative_actions']).copy(), np.asarray(info['reward'][1:]).copy(),
                                after.nonleaders.copy(), after.roles.copy(), bool(info['terminated'])))
                if len(pending) >= protocol['transition_batch_steps']:
                    flush()

            last_heartbeat = 0.
            maximum_leader_reference=0.

            def decision(row):
                nonlocal last_heartbeat,maximum_leader_reference
                if not train:
                    decision_rows.append(row)
                maximum_leader_reference=max(maximum_leader_reference,float(row['leader_speed_reference_max']))
                assert maximum_leader_reference<=.500001
                if stopping.is_set():
                    raise InterruptedError('Collector stopped by its learner')
                now = time.monotonic()
                if now - last_heartbeat > 5:
                    heartbeat = dict(at=stamp(), phase=job['kind'], worker=wid, episode_id=job['episode_id'],
                                     map_id=scene['id'], simulated_s=backend.tick / 60,
                                     policy_version=local_version, positions=row['positions'])
                    write(out / 'progress.json', heartbeat)
                    data.put(dict(type='heartbeat', **heartbeat))
                    last_heartbeat = now

            trainer.act = act
            trainer.env.reset = reset
            trainer.remember = remember
            try:
                result = trainer.run_episode(train=train, seed=job['seed'], decision_callback=decision)
            except RuntimeError as exc:
                if 'No waypoint satisfies' not in str(exc):
                    raise
                trainer.env.done = True
                result = dict(success=False, collision=False, native_contact=False, truncated=False,
                              termination_reason='initial_infeasible_waypoint', infeasible_waypoint=True,
                              simulated_seconds=backend.tick / 60, return_=[0.] * 4)
            finally:
                trainer.act = previous_act
                trainer.env.reset = previous_reset
            flush()
            frame = trainer.env.frame
            if frame.time_s > measure.samples[-1]['time_s'] + 1e-9:
                measure.sample(frame.time_s, frame.snapshot.positions, trainer.env.current.topology.parents,
                               frame.snapshot.headings, backend.traffic_positions())
            metrics = measure.finish(result)
            from regional_quality import regional_quality, motion_quality
            metrics['fixed_region']=regional_quality(measure.samples,scene['goal'])
            metrics.update(motion_quality(measure.samples,apf_stats))
            metrics['speed_guard_raise_fraction'] = apf_stats['guard_raised_boats']/max(1,3*apf_stats['calls'])
            metrics['speed_guard_mean_boost_mps'] = apf_stats['guard_speed_delta_sum']/max(1,3*apf_stats['calls'])
            if route is not None:
                metrics['mission_gates'] = route.summary()
                metrics['success'] = bool(metrics['success'] and route.complete)
                if result['success'] and not route.complete:
                    metrics['outcome'] = 'missing_required_gate'
            assert tensor_hash(nav.dynamic.actor) == lower_hash
            assert trainer.agent.updates == 0
            record = dict(at=stamp(), job=job, result=result, metrics=metrics, apf=apf_stats,
                          worker=wid, lower_hash=lower_hash, lower_unchanged=True,
                          policy_version_start=start_version, policy_version_end=local_version,
                          leader_speed_reference_max=maximum_leader_reference)
            if not train:
                from study_metrics import geometry_diagnostics
                record['geometry_diagnostics'] = geometry_diagnostics(dict(samples_10hz=measure.samples,
                    upper_before_2hz=upper_rows, lower_commands_10hz=lower_rows))
            if reward_rows:
                record['reward_component_mean']={k:float(np.mean([x[k] for x in reward_rows])) for k in reward_rows[0]}
            if not train or job['episode_id'] % 5 == 0 or job['episode_id'] <= 3:
                tag = f"ep{job['episode_id']:04d}" if train else job['evaluation_id']
                write(out / 'trajectories' / (tag + '.json'), dict(record=record, samples_10hz=measure.samples, upper_before_2hz=upper_rows, upper_after_2hz=decision_rows, lower_commands_10hz=lower_rows))
            data.put(dict(type='result', worker=wid, record=record))
            measure = route = None
        data.put(dict(type='worker_stopped', worker=wid))
    except BaseException:
        error = dict(at=stamp(), worker=wid, traceback=traceback.format_exc())
        write(RUN / f'worker_{wid}' / 'failure.json', error)
        data.put(dict(type='error', **error))
        raise
    finally:
        if backend is not None:
            backend.close()


def main():
    import psutil
    protocol = read(HERE / 'protocol.json')
    psutil.Process().cpu_affinity(protocol['learner_cpu'])
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    ev = bootstrap()
    import numpy as np
    import torch
    from runtime_support import tensor_hash, save_checkpoint, single_instance
    from formation.numeric_td3 import TD3, TD3Settings, ReplayBuffer
    from formation.safe_waypoints import SafeWaypointProjector
    check_sources(protocol)
    cfg = ev.common.validate(read(HERE / 'config.json'))
    settings = cfg['nonleader']['training']
    seed = settings['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    geometry = ev.common.StaticGeometry(HERE / 'map_bundle/00_main_training_geometry.json')
    w = cfg['waypoint']

    def make_agent(device):
        projector = SafeWaypointProjector(geometry, w['radius_min_m'], w['radius_max_m'],
                                         cfg['mission']['hull_radius_m'] + w['static_clearance_m'],
                                         w['max_turn_deg'], True, w['safety_mode'], w['lidar_block_range_m'])
        return TD3(45, np.asarray(w['low_xy']), np.asarray(w['high_xy']),
                   TD3Settings(**cfg['nonleader']['td3']), True, device,
                   w['radius_min_m'], w['radius_max_m'], w['max_noise_fraction'], projector)

    agent = make_agent('cpu')
    replay = ReplayBuffer(settings['replay_capacity'], 45, seed)
    source = protocol.get('source_actor')
    if source:
        source_path = HERE.parent / source['relative_path']
        assert sha(source_path) == source['file_sha256']
        source_state = torch.load(source_path, map_location='cpu', weights_only=False)
        agent.actor.load_state_dict(source_state['actor'])
        assert tensor_hash(agent.actor) == source['actor_hash']
        agent.actor_target.load_state_dict(agent.actor.state_dict())
    else:
        assert protocol['upper_init_mode']=='random'
        assert tensor_hash(agent.actor) != protocol['reference_upper_actor_hash']
    initial_actor = tensor_hash(agent.actor)
    initial_critic = tensor_hash(agent.critic)
    assert agent.updates == replay.size == 0
    assert not agent.actor_optimizer.state and not agent.critic_optimizer.state
    assert tensor_hash(agent.actor_target) == initial_actor
    assert tensor_hash(agent.critic_target) == initial_critic
    assert initial_actor != read(BASE / 'formation_rl_apf_alignment_20261102/v5_final_verification.json')['upper_actor_hash']
    if '--preflight' in sys.argv:
        for scene in ev.MAPS['scenes']:
            ev.install_map(scene)
        print(json.dumps(dict(preflight='passed', initial_actor_hash=initial_actor,
              random_critic_hash=initial_critic, target_networks_synchronized=True,
              pretrained_upper_loaded=bool(protocol.get('source_actor')), optimizer_states_empty=True, replay_size=0,
              reward_source_verified=True, native_maps_verified=len(ev.MAPS['scenes']),
              cuda_available=torch.cuda.is_available(), config=cfg['reward'])))
        return
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / 'actors').mkdir(exist_ok=True)
    with single_instance(RUN):
        run_loop(ev, protocol, cfg, agent, replay, make_agent, initial_actor,
                 initial_critic, tensor_hash, save_checkpoint)


def run_loop(ev, protocol, cfg, agent, replay, make_agent, initial_actor, initial_critic, tensor_hash, save_checkpoint):
    import numpy as np
    import torch
    import psutil
    import shutil
    from collections import deque
    settings = cfg['nonleader']['training']
    seed = settings['seed']
    target = protocol['budget_training_episodes']
    assert target == settings['episodes'] and target > 0
    assert target % protocol['validation_every_completed_episodes'] == 0
    assert settings['updates_per_step'] == 1
    completed = steps = 0
    recent = deque(maxlen=50)
    best_rank = None
    benchmark_done = False
    completed_ids = []
    resumed = False
    if (RUN / 'latest.pt').exists():
        state = torch.load(RUN / 'latest.pt', map_location='cpu', weights_only=False)
        assert state['protocol'] == protocol and state['config'] == cfg
        device = state['learner_device']
        agent = make_agent(device)
        agent.load_state_dict(state['agent'])
        replay.load_state_dict(state['replay'])
        completed, steps = state['completed_episodes'], state['steps']
        completed_ids = state['completed_ids']
        assert sorted(completed_ids) == list(range(1, completed + 1))
        recent.extend(state['recent'])
        best_rank = tuple(state['best_rank']) if state['best_rank'] is not None else None
        benchmark_done = state['benchmark_done']
        torch.set_rng_state(state['torch_rng'])
        if state['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
        resumed = True
        # An interrupted block is rerun from its last complete barrier checkpoint.
        # Keep every old attempt, rather than quietly counting it as new evidence.
        if (RUN / 'episodes.jsonl').exists():
            lines = [json.loads(s) for s in (RUN / 'episodes.jsonl').read_text('utf-8').splitlines()]
            orphan = [r for r in lines if r['job']['episode_id'] > completed]
            if orphan:
                write(RUN / f'resume_orphans_after_{completed:04d}_{int(time.time())}.json', orphan)
                kept = [r for r in lines if r['job']['episode_id'] <= completed]
                (RUN / 'episodes.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in kept), 'utf-8')
    else:
        write(RUN / 'initialization.json', dict(at=stamp(), upper_initialization=('EP2800_actor_fresh_critics' if protocol.get('source_actor') else 'random'),
              pretrained_upper_loaded=bool(protocol.get('source_actor')), seed=seed, actor_hash=initial_actor, critic_hash=initial_critic,
              target_networks_copied_from_current_online=True, optimizer_states_empty=True,
              replay_size=0, steps=0, episodes=0, updates=0, lower_frozen=True,
              lower_checkpoint='EP1860', reward_formula_sha256=protocol['source_sha256']['formation_300s_goalspace_20261027/formation/rewards.py']))
        save_checkpoint(RUN / 'initial_state.pt', dict(agent=agent.state_dict(), config=cfg, protocol=protocol,
                                                      replay_size=0, episodes=0, steps=0))
    ctx = mp.get_context('spawn')
    shared = {k: v.detach().cpu().clone().share_memory_() for k, v in agent.actor.state_dict().items()}
    lock = ctx.Lock()
    version = ctx.Value('q', agent.updates)
    global_steps = ctx.Value('q', steps)
    stopping = ctx.Event()
    data = ctx.Queue(maxsize=16)
    commands = [ctx.Queue(maxsize=2) for _ in range(protocol['workers'])]
    workers = [ctx.Process(target=collector, args=(i, commands[i], data, shared, lock, version,
                          global_steps, stopping, protocol), name=f'native_collector_{i}') for i in range(len(commands))]
    started = time.monotonic()
    initial_steps = steps
    heartbeat = {}
    latest_metrics = {}
    last_status = 0.
    last_resource_check = 0.
    active = set()
    next_id = completed + 1
    phase = 'starting'

    def publish():
        with lock:
            for k, v in agent.actor.state_dict().items():
                shared[k].copy_(v.detach().cpu())
            version.value = agent.updates

    def status(force=False):
        nonlocal last_status, last_resource_check
        now = time.monotonic()
        if now - last_resource_check >= 30:
            ram = psutil.virtual_memory().available / 2**30
            disk = shutil.disk_usage(HERE).free / 2**30
            if ram < 10 or disk < 50:
                raise RuntimeError(f'Resource reserve exhausted: RAM {ram:.2f}GB disk {disk:.2f}GB')
            last_resource_check = now
        if force or now - last_status >= 5:
            m = [r['metrics'] for r in recent]
            write(RUN / 'progress.json', dict(at=stamp(), phase=phase, episode=completed, assigned_episodes=next_id-1,
                  target_episodes=target, steps=steps, updates=agent.updates, replay_size=replay.size,
                  learner_device=str(agent.device), resumed=resumed, workers=len(workers),
                  upper_steps_per_wall_s=(steps-initial_steps)/max(.01, now-started),
                  elapsed_wall_s=now-started, recent_n=len(m), recent_success=sum(x['success'] for x in m),
                  recent_contact=sum(x['collision'] for x in m),
                  recent_mean_formation_error_m=float(np.mean([x['normalized_formation_error']*5 for x in m])) if m else None,
                  recent_mean_band_fraction=float(np.mean([x['all_five_edges_within_0p5m_fraction'] for x in m])) if m else None,
                  active_workers=sorted(active), worker_progress=heartbeat, metrics=latest_metrics,
                  random_upper_initialization=not bool(protocol.get('source_actor')), source_actor_episode=(protocol.get('source_actor') or {}).get('episode'), sector_extra_deg=protocol['sector_extra_deg'], lower_frozen=True, apf=protocol['apf']))
            last_status = now

    def checkpoint(reason):
        assert not active, 'Consistent recovery snapshots require all collectors at episode boundaries'
        if replay.size:
            from policy_health import summarize
            health = summarize(agent.actor, replay, agent.updates, completed)
            write(RUN / 'policy_health.json', health)
            append(RUN / 'policy_health.jsonl', health)
        state = dict(format='scratch_upper_parallel_v1', protocol=protocol, config=cfg,
                     completed_episodes=completed, completed_ids=completed_ids.copy(), steps=steps,
                     agent=agent.state_dict(), replay=replay.state_dict(), learner_device=str(agent.device),
                     recent=list(recent), best_rank=best_rank, benchmark_done=benchmark_done,
                     torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                     numpy_rng=np.random.get_state(), python_rng=random.getstate(), at=stamp(), reason=reason)
        save_checkpoint(RUN / 'latest.pt', state)
        if completed % 250 == 0:
            save_checkpoint(RUN / f'checkpoint_ep_{completed:04d}.pt', state)
        save_checkpoint(RUN / 'actors' / f'ep{completed:04d}.pt', dict(actor=agent.actor.state_dict(), source_episode=completed,
                        protocol=protocol, actor_hash=tensor_hash(agent.actor), updates=agent.updates))

    def benchmark():
        nonlocal agent, benchmark_done
        fresh_state = deepcopy(agent.state_dict())
        rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
               deepcopy(replay.rng.bit_generator.state))
        timings = {}
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            candidate = make_agent(device)
            candidate.load_state_dict(fresh_state)
            for _ in range(2):
                candidate.update(replay, settings['batch_size'])
            if device == 'cuda':
                torch.cuda.synchronize()
            begin = time.perf_counter()
            for _ in range(8):
                candidate.update(replay, settings['batch_size'])
            if device == 'cuda':
                torch.cuda.synchronize()
            timings[device] = (time.perf_counter()-begin)/8
            del candidate
        chosen = min(timings, key=timings.get)
        agent = make_agent(chosen)
        agent.load_state_dict(fresh_state)
        torch.set_rng_state(rng[0])
        if rng[1] is not None:
            torch.cuda.set_rng_state_all(rng[1])
        replay.rng.bit_generator.state = rng[2]
        assert agent.updates == 0 and tensor_hash(agent.actor) == initial_actor
        write(RUN / 'device_benchmark.json', dict(at=stamp(), seconds_per_update=timings, selected=chosen,
              benchmark_models_discarded=True, official_agent_unchanged=True, benchmark_data='Only fresh current-run transitions; no old replay'))
        benchmark_done = True

    maps = read(HERE / 'map_bundle/maps.json')

    def training_job(i):
        rng = np.random.default_rng(seed + 100000 + i)
        poses = np.asarray(cfg['mission']['initial_poses'], dtype=float).copy()
        poses[:, :2] += rng.uniform(-.12, .12, (4, 2))
        poses[:, 2] += rng.uniform(-np.radians(3), np.radians(3))
        return dict(kind='train', episode_id=i, map_id=maps['training_id'], seed=seed+100000+i, poses=poses.tolist())

    def dispatch(wid, job):
        assert wid not in active
        commands[wid].put(job)
        active.add(wid)

    def receive():
        try:
            item = data.get(timeout=5)
        except queue.Empty:
            for worker in workers:
                if worker.exitcode is not None:
                    raise RuntimeError(f'Collector {worker.name} exited unexpectedly: {worker.exitcode}')
            status()
            return None
        if item['type'] == 'error':
            raise RuntimeError(item['traceback'])
        if item['type'] == 'heartbeat':
            heartbeat[str(item['worker'])] = {k:v for k,v in item.items() if k != 'type'}
        return item

    def validation(final_acceptance=False):
        nonlocal best_rank, phase
        phase = 'validation'
        before = tensor_hash(agent.actor)
        publish()
        jobs = []
        for scene in maps['scenes']:
            for repeat in range(protocol['final_validation_repeats'] if final_acceptance else protocol['validation_repeats']):
                eval_seed=(20262204 if final_acceptance else 20261204)+repeat
                rng = np.random.default_rng(eval_seed)
                poses = np.asarray(scene['initial_poses'], dtype=float).copy()
                poses[:, :2] += rng.uniform(-.12, .12, (4, 2))
                poses[:, 2] += rng.uniform(-.015, .015, 4)
                jobs.append(dict(kind='validation', episode_id=completed, map_id=scene['id'], seed=eval_seed,
                                 evaluation_id=f'ep{completed:04d}_{"acceptance_" if final_acceptance else ""}{scene["id"]}_s{repeat}', poses=poses.tolist()))
        results = []
        for wid in range(len(workers)):
            if jobs:
                dispatch(wid, jobs.pop(0))
        while active:
            item = receive()
            if item and item['type'] == 'result':
                wid = item['worker']
                active.remove(wid)
                results.append(item['record'])
                if jobs:
                    dispatch(wid, jobs.pop(0))
            elif item and item['type'] == 'transitions':
                raise AssertionError('Evaluation must never enter the training replay')
            status()
        assert tensor_hash(agent.actor) == before
        ms = [r['metrics'] for r in results]
        eligible_errors = [m['normalized_formation_error']*5 for m in ms if m['success']]
        error = float(np.mean(eligible_errors or [m['normalized_formation_error']*5 for m in ms]))
        from regional_quality import aggregate
        region=aggregate(ms)
        from study_metrics import selection_rank
        rank = selection_rank(ms, region)
        successes = sum(m['success'] for m in ms)
        collisions = sum(m['collision'] for m in ms)
        report = dict(at=stamp(), episode=completed, final_acceptance=final_acceptance, n=len(results), successes=successes, collisions=collisions,
                      mean_formation_error_m=error, ranking=list(rank), results=results,
                      fixed_region=region, training_replay_unchanged=True, actor_hash=before, lower_frozen=True,
                      interpretation=f'Six fixed starts on this main map every 100 training episodes; final EP{target} uses 20 distinct acceptance starts. Validation never enters replay. One training seed only.')
        write(RUN / 'validation' / (f'ep{completed:04d}'+('_acceptance' if final_acceptance else '')+'.json'), report)
        append(RUN / 'validations.jsonl', report)
        if not final_acceptance and (best_rank is None or rank > best_rank):
            best_rank = rank
            save_checkpoint(RUN / 'best_actor.pt', dict(actor=agent.actor.state_dict(), source_episode=completed,
                            protocol=protocol, validation_rank=list(rank), actor_hash=before))
            write(RUN / 'best_selection.json', dict(episode=completed, rank=list(rank), actor_hash=before,
                  selection_rule=protocol['selection_rule']))

    try:
        if not resumed:
            checkpoint('initial_online_state')
        for worker in workers:
            worker.start()
        write(RUN / 'processes.json', dict(learner_pid=os.getpid(), workers=[dict(pid=p.pid, name=p.name) for p in workers], at=stamp()))
        if completed==0 and not (RUN/'validation/ep0000.json').exists():
            validation()
            checkpoint('initial_policy_validation')
        while completed < target:
            phase = 'training'
            end = min(3 if completed < 3 else (completed//25+1)*25, target)
            for wid in range(len(workers)):
                if next_id <= end:
                    dispatch(wid, training_job(next_id))
                    next_id += 1
            while active:
                item = receive()
                if item and item['type'] == 'transitions':
                    for obs, roles, actions, rewards, next_obs, next_roles, terminated in item['cycles']:
                        for j in range(3):
                            replay.add(obs[j], int(roles[j]), actions[j], float(rewards[j]),
                                       next_obs[j], int(next_roles[j]), bool(terminated))
                        steps += 1
                        global_steps.value = steps
                        if replay.size >= settings['learning_starts']:
                            if not benchmark_done:
                                phase = 'device_benchmark'
                                status(True)
                                benchmark()
                                phase = 'training'
                            latest_metrics = agent.update(replay, settings['batch_size'])
                            assert all(np.isfinite(v) for v in latest_metrics.values())
                            if agent.updates == 2 or agent.updates % 1000 == 0:
                                from policy_health import summarize
                                health = summarize(agent.actor, replay, agent.updates, completed)
                                write(RUN / 'policy_health.json', health)
                                append(RUN / 'policy_health.jsonl', health)
                            if agent.updates % protocol['shared_policy_publish_updates'] == 0:
                                publish()
                            if agent.updates >= 2 and not (RUN / 'learning_verified.json').exists():
                                assert tensor_hash(agent.actor) != initial_actor
                                assert tensor_hash(agent.critic) != initial_critic
                                write(RUN / 'learning_verified.json', dict(at=stamp(), updates=agent.updates, steps=steps,
                                      replay_size=replay.size, actor_changed=True, critic_changed=True,
                                      actor_optimizer_populated=bool(agent.actor_optimizer.state),
                                      critic_optimizer_populated=bool(agent.critic_optimizer.state),
                                      actor_hash=tensor_hash(agent.actor), critic_hash=tensor_hash(agent.critic)))
                elif item and item['type'] == 'result':
                    wid = item['worker']
                    active.remove(wid)
                    record = item['record']
                    i = record['job']['episode_id']
                    assert record['job']['kind'] == 'train' and i not in completed_ids
                    completed_ids.append(i)
                    completed += 1
                    record.update(completed_training_episodes=completed, learner_steps=steps,
                                  learner_updates=agent.updates, learner_actor_hash=tensor_hash(agent.actor))
                    append(RUN / 'episodes.jsonl', record)
                    recent.append(record)
                    if next_id <= end:
                        dispatch(wid, training_job(next_id))
                        next_id += 1
                status()
            assert completed == end and sorted(completed_ids) == list(range(1, completed+1))
            publish()
            checkpoint('training_block_complete')
            status(True)
            if (RUN / 'STOP_REQUESTED').exists():
                phase = 'stopped_at_checkpoint'
                status(True)
                return
            if completed % protocol['validation_every_completed_episodes'] == 0:
                validation()
                checkpoint('after_validation')
        final_state=deepcopy(agent.actor.state_dict())
        best=torch.load(RUN/'best_actor.pt',map_location='cpu',weights_only=False)
        agent.actor.load_state_dict(best['actor'])
        validation(final_acceptance=True)
        acceptance_name = f'validation/ep{target:04d}_acceptance.json'
        acceptance=read(RUN/acceptance_name)
        region=acceptance['fixed_region']
        criteria=dict(successes=acceptance['successes']==20,zero_contacts=acceptance['collisions']==0,
                      wide_coverage=region['wide_covered_episodes']==20,
                      wide_collinearity=region['wide_line_fraction'] is not None and region['wide_line_fraction']<=.20,
                      wide_spacing=region['wide_spacing_error_m'] is not None and region['wide_spacing_error_m']<=1.5,
                      wide_span=region['wide_width_m'] is not None and region['wide_width_m']>=4.5,
                      second_wide_coverage=region['wide_second_covered_episodes']==20,
                      second_wide_line=region['wide_second_line_fraction'] is not None and region['wide_second_line_fraction']<=.20,
                      second_wide_spacing=region['wide_second_spacing_error_m'] is not None and region['wide_second_spacing_error_m']<=1.5)
        write(RUN/'quality_review.json',dict(selected_episode=best['source_episode'],criteria=criteria,
              meets_provisional_quality_target=all(criteria.values()),final_acceptance=acceptance_name,
              note='Quality thresholds are assessment only, never reward terms or early-stop rules. Width alone does not establish coherent formation.'))
        agent.actor.load_state_dict(final_state)
        publish()
        phase = 'budget_complete'
        write(RUN / 'complete.json', dict(at=stamp(), training_episodes=completed, requested_budget=target,
              automatic_extension=False, final_actor_hash=tensor_hash(agent.actor), updates=agent.updates,
              random_upper_initialization=not bool(protocol.get('source_actor')), source_actor_episode=(protocol.get('source_actor') or {}).get('episode'), sector_extra_deg=protocol['sector_extra_deg'], lower_frozen=True, final_validation=f'validation/ep{target:04d}.json',
              selected_episode=best['source_episode'],selected_fresh_validation=acceptance_name))
        status(True)
    except BaseException:
        phase = 'failed'
        write(RUN / 'failure.json', dict(at=stamp(), episode=completed, steps=steps, updates=agent.updates,
                                       error=traceback.format_exc(), latest_consistent_checkpoint='latest.pt'))
        status(True)
        raise
    finally:
        stopping.set()
        for command in commands:
            try:
                command.put_nowait(None)
            except queue.Full:
                pass
        for worker in workers:
            if worker.pid is None:
                continue
            worker.join(timeout=8)
            if worker.is_alive():
                # Only this run's owned descendants; never stop another task.
                try:
                    descendants = psutil.Process(worker.pid).children(recursive=True)
                except psutil.NoSuchProcess:
                    descendants = []
                for child in descendants:
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                worker.terminate()
                worker.join(timeout=5)


if __name__ == '__main__':
    mp.freeze_support()
    main()
