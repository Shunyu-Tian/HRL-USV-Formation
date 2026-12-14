"""V20 main-only recovery: HER, real success replay, correlated noise, frozen suites."""
import argparse,json,math,random,time,io,hashlib,uuid
from datetime import datetime,timezone,timedelta
import os
import psutil
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from agent import TD3
from replay import Replay
from curriculum import Curriculum
from environment import StaticEnv,scenes,ROOT,OUT
from contract import require_approval,sha
from observation import SIZE,SCHEMA,MAX_SPEED,MAX_YAW_RATE
from checkpoint_io import save as save_checkpoint,load as load_checkpoint,event as runtime_event,now
from exploration import CorrelatedNoise
from hindsight import Hindsight
from route_sampling import RouteGeometry
from completion import same_policy,passed_main,candidate_proof,passed_focus
from action_constraints import EXECUTION_HIGH
from lake.pd import PDGains
from diagnostics import due as route_probe_due,probe as probe_routes

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)
def append(path,value):
    with Path(path).open('a',encoding='utf-8') as stream:stream.write(json.dumps(value,ensure_ascii=False)+'\n')
def config():
    cfg=read(ROOT/'configs/training.json')
    if cfg['observation_size']!=SIZE or cfg['waves']!=1 or cfg['import_legacy_weights'] or cfg['import_legacy_replay']:raise ValueError('Static observation/legacy configuration mismatch')
    if cfg['training_maps']!=['main'] or cfg['curriculum']['scene_sequence']!=['main']:raise ValueError('Only the main map is authorized for training')
    if cfg['dynamic_reward_enabled'] or cfg['artificial_obstacle_speed_cap']:raise ValueError('Unexpected dynamic reward or obstacle speed rule')
    if cfg.get('control',{}).get('reference_slew') is not False or cfg['control']['kind']!='pd_direct_setpoint_v1':
        raise ValueError('Direct PD without reference slew is required')
    if not np.allclose(cfg['reward']['action_change_scale'],[MAX_SPEED,MAX_YAW_RATE]) or cfg['reward']['action_change_source']!='pd_applied_reference':
        raise ValueError('Smoothness reward must use the current observation scales and applied PD reference')
    if cfg.get('her',{}).get('enabled'):
        if cfg['her']['goals_per_episode']!=2 or cfg['her']['distance']!='euclidean':raise ValueError('Unexpected HER contract')
        if cfg['successful_replay']['batch_fraction']!=.2 or not cfg['successful_replay']['original_goal_success_only']:raise ValueError('Unexpected success replay contract')
        if cfg['exploration']['rho']!=.95 or cfg['exploration']['units']!='physical_mps_rad_s':raise ValueError('Unexpected exploration contract')
    if cfg['timeout_mode']!='finite_horizon_terminal_no_bootstrap':raise ValueError('Timeout/timer contract differs')
    if cfg['action_constraints']['actor_slew']!=[.14,.09] or cfg['action_constraints']['environment_slew']!=[.2,.14]:
        raise ValueError('Action slew contract differs')
    if not np.allclose([cfg['pd_maximum_reference_mps'],cfg['control']['maximum_speed_reference_mps'],
                        PDGains().maximum_reference_mps,EXECUTION_HIGH[0]],[MAX_SPEED]*4):
        raise ValueError('Configuration, action projection and PD speed ceilings differ')
    for scene in scenes().values():
        if scene.get('static_only') is not True or scene.get('dynamic_obstacles'):raise ValueError('A moving obstacle scene is not allowed')
    torch.set_num_threads(cfg['cpu_threads']);return cfg
def checkpoint(path,agent,replay,curriculum,episode,steps,contract,*,reason='periodic',segment=None,last_complete_episode=None,extras=None,completion=None):
    data=dict(agent=agent.state_dict(),replay=replay.state_dict(),curriculum=curriculum.state_dict(),
        episode=episode,steps=steps,contract=contract,torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
        format_version=2,segment=segment,last_complete_episode=episode if last_complete_episode is None else last_complete_episode,
        curriculum_progress=curriculum.progress())
    data['training_extras']={k:v.state_dict() for k,v in (extras or {}).items()}
    if completion is not None:data['training_completion']=completion
    data.update(getattr(agent,'continuation_provenance',{}))
    pending=curriculum.last_promotion
    proof=pending if reason=='promotion' or (reason=='resume' and pending and pending.get('episode')==episode) else None
    return save_checkpoint(path,data,reason=reason,promotion=proof)

def completed_lines(path):
    path=Path(path)
    if not path.exists():return []
    return [json.loads(x) for x in path.read_bytes().split(b'\n')[:-1] if x.strip()]

def pause_requested(folder,segment):
    return any(r.get('command')=='pause' and (r.get('target_pid')==os.getpid() or r.get('target_segment')==segment)
        for r in completed_lines(folder/'control.jsonl'))

def retryable_infrastructure_error(exc):
    return isinstance(exc,(TimeoutError,ConnectionError)) or (isinstance(exc,OSError) and getattr(exc,'winerror',None) in (32,33))

def probe_main(agent,env,folder,episode,contract):
    """Resume committed cases of one frozen main probe; never drop a failure."""
    cases=read(OUT/'prepared/development_cases.json')['main'];results=[]
    if len(cases)!=100 or len({c['id'] for c in cases})!=100:raise ValueError('Main probe requires 100 registered unique cases')
    probe=folder/'main_development'/f'episode_{episode:06d}';probe.mkdir(parents=True,exist_ok=True)
    snapshot=probe/'frozen_policy.pt'
    if snapshot.exists():
        frozen=torch.load(snapshot,weights_only=False)
        if frozen['contract']!=contract or frozen['episode']!=episode or not same_policy(frozen['agent'],agent.state_dict()):
            raise ValueError('Interrupted probe belongs to a different policy')
    else:
        temp=snapshot.with_suffix('.tmp')
        torch.save(dict(agent=agent.state_dict(),contract=contract,episode=episode),temp);temp.replace(snapshot)
    was_training=agent.actor.training;record_her=env.record_her
    agent.actor.eval();env.record_her=False
    try:
        for i,case in enumerate(cases):
            case_path=probe/(case['id']+'.json')
            if case_path.exists():
                retained=read(case_path)
                if retained['declared_case']!=case:raise ValueError('Retained probe case differs')
                result=retained['result']
            else:
                s,info=env.reset(case);done=False;trajectory=[]
                while not done:
                    s,r,done,info=env.step(agent.action(s));trajectory.append(dict(reward=r,info=info))
                result=dict(case=case['id'],success=info['success'],collision=info['collision'],timeout=info['timeout'],route_violation=info['route_violation'])
                write(case_path,dict(declared_case=case,result=result,trajectory=trajectory))
            results.append(result)
            # A ten-case probe that fails is not promoted to a 100-case claim.
            if i==9 and not all(r['success'] for r in results):break
    finally:agent.actor.train(was_training);env.record_her=record_her
    failures={name:sum(r[key] for r in results) for name,key in
              [('collisions','collision'),('timeouts','timeout'),('route_violations','route_violation')]}
    summary=dict(episode=episode,contract=contract,checkpoint=str(snapshot),checkpoint_sha256=sha(snapshot),
        cases=len(results),success=sum(r['success'] for r in results),**failures,
        main100_passed=len(results)==100 and all(r['success'] for r in results) and not any(failures.values()),
        validation_maps_used=False,training_updates_during_probe=0)
    write(probe/'summary.json',summary);write(folder/'latest_main_probe.json',summary);return summary

def main_probe_due(episode,curriculum,cfg):
    if cfg['curriculum'].get('spatial_tasks',{}).get('enabled'):
        progress=curriculum.progress()
        if progress.get('window_cases',0)<40 or progress.get('successes',0)<36 or progress.get('collisions',3)>2:return False
    focus=cfg['curriculum'].get('route_focus',{})
    period=focus['probe_every_episodes'] if focus.get('enabled') else cfg.get('main_probe_every_episodes',100)
    return (episode>0 and episode%period==0
            and cfg['main_development_probe_after_final_stage'] and curriculum.stage==len(curriculum.bins)-1)

@contextmanager
def training_lock(folder):
    # The Windows kernel releases this byte lock even after forced termination.
    import msvcrt
    with (folder/'run.lock').open('a+b') as stream:
        if not stream.tell():stream.write(b'0');stream.flush()
        stream.seek(0)
        try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:raise RuntimeError('Another V20 trainer owns this output directory') from exc
        try:yield
        finally:stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)

def train(args):
    if not config().get('training_enabled',False):raise RuntimeError('本轮只调整和测试；正式训练保持暂停。')
    receipt=require_approval();cfg=config();folder=OUT/'training';folder.mkdir(parents=True,exist_ok=True)
    if not cfg.get('fresh_training',True) and not args.resume:raise ValueError('This audited continuation requires --resume')
    with training_lock(folder):_train(args,receipt,cfg)

def _train(args,receipt,cfg):
    torch.set_num_threads(cfg['cpu_threads'])
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
    agent=TD3(cfg);curriculum=Curriculum(cfg,read(OUT/'prepared/start_pools.json'))
    folder=OUT/'training';folder.mkdir(parents=True,exist_ok=True);latest=folder/'latest.pt'
    if not args.resume and latest.exists():raise FileExistsError('Existing scratch run; use --resume for this same run')
    if not args.resume and (folder/'episodes.jsonl').exists():raise FileExistsError('Interrupted run without checkpoint; preserve and inspect before restart')
    data=None;recovery=None
    if args.resume:
        data,recovery=load_checkpoint(latest,receipt['fingerprint'])
        if data['agent']['schema']!=SCHEMA:raise ValueError('Resume observation schema differs')
        if data.get('training_completion'):raise RuntimeError('Training already completed; use the workflow to validate the frozen candidate')
    replay_options=cfg.get('successful_replay',{})
    replay=Replay(folder/'replay',cfg['replay_capacity'],cfg['seed'],create=not args.resume,
        success_fraction=replay_options.get('batch_fraction',0.),success_capacity=replay_options.get('capacity',100000),
        her_max_fraction=cfg['her']['maximum_pool_fraction'],
        success_episodes=replay_options['episodes_per_static_stage'],learning=cfg.get('replay_learning'));episode=steps=0
    exploration=CorrelatedNoise(cfg['exploration'],cfg['seed']) if cfg.get('exploration',{}).get('enabled') else None
    hindsight=Hindsight(cfg,cfg['seed']) if cfg.get('her',{}).get('enabled') else None
    route_geometry=RouteGeometry(OUT/'prepared/route_geometry.json') if cfg['curriculum'].get('route_sampling',{}).get('enabled') else None
    extras={k:v for k,v in [('exploration',exploration),('hindsight',hindsight)] if v is not None}
    if args.resume:
        agent.load_state_dict(data['agent']);replay.load_state_dict(data['replay']);curriculum.load_state_dict(data['curriculum'])
        episode=data['episode'];steps=data['steps'];torch.set_rng_state(data['torch_rng']);np.random.set_state(data['numpy_rng']);random.setstate(data['python_rng'])
        for k,v in extras.items():
            if k not in data.get('training_extras',{}):raise ValueError('Checkpoint lacks the current training extension: '+k)
            v.load_state_dict(data['training_extras'][k])
        # Preserve audited continuation provenance across every durable checkpoint.
        agent.continuation_provenance={k:data[k] for k in ['migration','pilot','offline_warmstart','continuation_commit','fullmap_migration','gate01_migration'] if k in data}
    else:
        initial=torch.load(OUT/'prepared/initial.pt',weights_only=True)
        if initial['updates']!=0:raise ValueError('Initial network is not untrained')
        agent.load_state_dict(initial)
    last_complete_episode=data.get('last_complete_episode',episode) if data else 0
    prior_segments=completed_lines(folder/'segments.jsonl')
    parent_segment=prior_segments[-1]['segment'] if prior_segments else None
    segment=('resume_'+uuid.uuid4().hex[:10]) if args.resume else 'initial'
    traces=folder/'traces'/segment;traces.mkdir(parents=True,exist_ok=False)
    started=now();birth=psutil.Process().create_time()
    previous_identity=read(folder/'run_identity.json') if (folder/'run_identity.json').exists() else {}
    run_started=previous_identity.get('run_started_at',previous_identity.get('started_at',started))
    append(folder/'segments.jsonl',dict(segment=segment,parent_segment=parent_segment,resume=args.resume,recovered_episode=episode,
        last_complete_episode=last_complete_episode,recovered_steps=steps,initial_updates=agent.updates,pid=os.getpid(),birth=birth,
        current_stage=curriculum.stage,progress=curriculum.progress(),started_at=started,contract=receipt['fingerprint'],
        protocol_version=2,training_maps=['main'],waves=1.,run_started_at=run_started,
        checkpoint_sha256=recovery['sha256'] if recovery else sha(OUT/'prepared/initial.pt')))
    write(folder/'run_identity.json',dict(pid=os.getpid(),segment=segment,seed=cfg['seed'],schema=SCHEMA,
        started_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),contract=receipt['fingerprint'],
        initial_sha256=sha(OUT/'prepared/initial.pt'),training_maps=['main'],validation_only_maps=cfg['validation_only_maps'],
        waves=1.,fresh=not args.resume,initial_steps=steps,initial_updates=agent.updates,birth=birth,protocol_version=2,run_started_at=run_started))
    runtime_event(folder,'segment_started',segment=segment,pid=os.getpid(),birth=birth,episode=episode,steps=steps,
        updates=agent.updates,progress=curriculum.progress(),recovery=recovery)
    failure=folder/'failure.json'
    if failure.exists():
        failures=folder/'failures';failures.mkdir(exist_ok=True);failure.replace(failures/(segment+'.json'))
    opened=None;env=None;completion=None
    pending_probe=bool(args.resume and main_probe_due(episode,curriculum,cfg))
    pending_route_probe=bool(args.resume and route_probe_due(episode,cfg) and not
        (folder/'route_diagnostics'/f'episode_{episode:06d}'/'summary.json').exists())
    def route_diagnostic():
        summary=probe_routes(agent,env,folder,episode,receipt['fingerprint'],
            read(OUT/'prepared/route_diagnostic_cases.json'))
        runtime_event(folder,'route_probe_finished',segment=segment,**summary)
        print(json.dumps(dict(route_diagnostic=summary)),flush=True)
    def finish_if_main_passed():
        nonlocal completion
        focus=None
        if cfg['curriculum'].get('route_focus',{}).get('enabled'):
            focus_cases=read(OUT/'prepared/gate01_gate_cases.json')
            focus=probe_routes(agent,env,folder/'gate01_acceptance',episode,receipt['fingerprint'],focus_cases)
            focus['case_file_sha256']=sha(OUT/'prepared/gate01_gate_cases.json')
            focus['acceptance_role']='required_main_route_regression'
            focus_path=folder/'gate01_acceptance'/'route_diagnostics'/f'episode_{episode:06d}'/'summary.json'
            write(focus_path,focus)
            runtime_event(folder,'gate01_acceptance_finished',segment=segment,**focus)
            if not passed_focus(focus):return False
        spatial=None
        if cfg['curriculum'].get('spatial_tasks',{}).get('enabled'):
            spatial=probe_routes(agent,env,folder/'spatial_acceptance',episode,receipt['fingerprint'],read(OUT/'prepared/spatial_acceptance_cases.json'))
            runtime_event(folder,'spatial_acceptance_finished',segment=segment,**spatial)
            if spatial['success']<36 or spatial['collision']>2:return False
        checkpoint(latest,agent,replay,curriculum,episode,steps,receipt['fingerprint'],
            reason='before_main_probe',segment=segment,extras=extras)
        runtime_event(folder,'main_probe_started',segment=segment,episode=episode,steps=steps)
        probe=probe_main(agent,env,folder,episode,receipt['fingerprint'])
        if focus is not None:probe['focus_probe_summary']=str(focus_path)
        if spatial is not None:
            probe['spatial_probe_summary']=str(folder/'spatial_acceptance'/'route_diagnostics'/f'episode_{episode:06d}'/'summary.json')
        if spatial is not None or focus is not None:
            write(Path(probe['checkpoint']).parent/'summary.json',probe)
            write(folder/'latest_main_probe.json',probe)
        print(json.dumps(dict(main_development=probe)),flush=True)
        runtime_event(folder,'main_probe_finished',segment=segment,**probe)
        if not passed_main(probe):return False
        completion=candidate_proof(probe,episode,receipt['fingerprint'])
        checkpoint(latest,agent,replay,curriculum,episode,steps,receipt['fingerprint'],
            reason='main_100_passed',segment=segment,extras=extras,completion=completion)
        runtime_event(folder,'training_completed',segment=segment,pid=os.getpid(),episode=episode,steps=steps,
            updates=agent.updates,progress=curriculum.progress(),reason='main_100_passed',completion=completion)
        return True
    try:
        if args.resume:
            resumed_checkpoint=checkpoint(latest,agent,replay,curriculum,episode,steps,receipt['fingerprint'],reason='resume',
                segment=segment,last_complete_episode=last_complete_episode,extras=extras)
            if resumed_checkpoint.get('handoff_file'):
                runtime_event(folder,'promotion_committed',segment=segment,source_segment=data.get('segment'),recovered=True,
                    episode=episode,steps=steps,progress=curriculum.progress(),promotion=curriculum.last_promotion,checkpoint=resumed_checkpoint)
        else:
            # A fresh run can recover even if the first engine/episode fails.
            checkpoint(latest,agent,replay,curriculum,0,0,receipt['fingerprint'],reason='initial',segment=segment,extras=extras)
        while episode<args.episodes or pending_probe or pending_route_probe:
            if opened!=curriculum.scene:
                if env:env.__exit__(None,None,None)
                opened=curriculum.scene;env=StaticEnv(scenes()[opened],cfg).__enter__()
                if opened!='main':raise RuntimeError('Validation maps cannot enter the learner')
                env.record_her=hindsight is not None
                if hindsight:hindsight.attach(env.field,route_geometry)
                lake=getattr(env,'lake',None);process=getattr(lake,'proc',None)
                runtime_event(folder,'environment_opened',segment=segment,scene=opened,
                    engine_pid=process.pid if process else None,session=getattr(lake,'session_uuid',None))
            if pending_probe:
                pending_probe=False
                if finish_if_main_passed():return
                if episode>=args.episodes:break
            if pending_route_probe:
                pending_route_probe=False;route_diagnostic()
                if episode>=args.episodes:break
            scene_label=cfg['scene_labels'][opened]
            case=curriculum.sample();delta=np.asarray(case.get('goal',scenes()[opened]['goal']))-[case['x'],case['y']]
            if 'yaw_deg' not in case:
                case['yaw_deg']=math.degrees(math.atan2(delta[1],delta[0]))+np.random.uniform(-90,90)
            case['phase_s']=np.random.uniform(0,4);state,info=env.reset(case)
            if exploration:exploration.reset()
            episode_transitions=[];hindsight_transitions=[]
            control_stats=dict(decisions=0,reference_speed_sum=0.,measured_speed_sum=0.,stopped_decisions=0,yaw_full_flips=0)
            previous_reference=None
            done=False;total=0.;metrics={};episode+=1
            replay.begin_episode(episode,route=case.get('route_code',0))
            trace_path=traces/f'episode_{episode:06d}.jsonl'
            with trace_path.open('x',encoding='utf-8') as trace:
                trace.write(json.dumps(dict(case=case,scene=opened))+'\n')
                while not done:
                    if steps<cfg['warmup_steps']:action=np.random.uniform([0.,-.45],[.6,.45]).astype(np.float32)
                    elif exploration:action=exploration.apply(agent.action(state),curriculum.stage,len(curriculum.bins),info['euclidean_distance_m'])
                    else:action=np.clip(agent.action(state)+np.random.normal(0,[.09,.08]),[0.,-.45],[.6,.45]).astype(np.float32)
                    action=agent.constrain(state,action)
                    before=info
                    next_state,reward,done,info=env.step(action);steps+=1;total+=reward
                    reference=info.get('pd_reference_action',info['action'])
                    control_stats['decisions']+=1;control_stats['reference_speed_sum']+=reference[0]
                    control_stats['measured_speed_sum']+=info['speed_mps'];control_stats['stopped_decisions']+=reference[0]<.05
                    if previous_reference is not None and reference[1]*previous_reference[1]<0 and min(abs(reference[1]),abs(previous_reference[1]))>.15:
                        control_stats['yaw_full_flips']+=1
                    previous_reference=reference
                    substeps=info.pop('_her_substeps',[])
                    executed=np.asarray(info['action'],np.float32)
                    outcome='success' if info['success'] else 'collision' if info['collision'] or info['route_violation'] else 'timeout' if info['timeout'] else 'ordinary'
                    replay.add(state,executed,reward*cfg['reward_scale'],next_state,info['discount'],scene_label,outcome=outcome)
                    if hindsight:hindsight_transitions.append(hindsight.collect(state,executed,reward,next_state,before,info,substeps))
                    if exploration:info['exploration']=dict(exploration.last)
                    if steps>=cfg['learning_starts'] and replay.size>=cfg['batch_size']:
                        metrics=agent.update(replay,cfg['batch_size'],scene=scene_label,allow_actor=steps>=cfg['actor_starts'])
                    trace.write(json.dumps(dict(step=steps,reward=reward,info=info))+'\n');state=next_state
                    if steps%100==0:
                        write(folder/'live.json',dict(at=datetime.now(timezone(timedelta(hours=8))).isoformat(),pid=os.getpid(),
                            ue_pid=env.lake.proc.pid,episode=episode,steps=steps,scene=opened,scene_label=scene_label,stage=case['stage'],
                            current_stage=curriculum.stage,updates=agent.updates,return_raw=total,elapsed_s=info['elapsed_s'],
                            geodesic_m=info['geodesic_distance_m'],euclidean_m=info['euclidean_distance_m'],metrics=metrics))
            her_result=hindsight.add_episode(hindsight_transitions,replay) if hindsight else None
            replay.finish_episode(outcome,control_stats['decisions'])
            promoted=curriculum.record(case,info)
            if promoted:curriculum.last_promotion['episode']=episode
            last_complete_episode=episode
            result=dict(segment=segment,episode=episode,steps=steps,scene=opened,stage=case['stage'],promoted=promoted,
                success=info['success'],collision=info['collision'],timeout=info['timeout'],route_violation=info['route_violation'],
                return_raw=total,elapsed_s=info['elapsed_s'],terminated=info['terminated'],truncated=info['truncated'],
                final_discount=info['discount'],scene_label=scene_label,updates=agent.updates,metrics=metrics,
                curriculum_stage=curriculum.stage,curriculum_progress=curriculum.progress(),sampling_kind=case.get('sampling_kind','current'),
                route_class=case.get('route_class'),route_family=case.get('route_family'),route_sampling_fallback=case.get('route_sampling_fallback',False))
            result.update(task_goal=env.goal.tolist(),spatial_task=case.get('spatial_task',False),start_cell=case.get('start_cell'),goal_cell=case.get('goal_cell'))
            result['replay']=replay.stats()
            decisions=control_stats['decisions']
            result['control_diagnostics']=dict(mean_u_reference=control_stats['reference_speed_sum']/decisions,
                mean_u=control_stats['measured_speed_sum']/decisions,stopped_fraction=control_stats['stopped_decisions']/decisions,
                yaw_full_flips=control_stats['yaw_full_flips'],yaw_full_flips_per_s=control_stats['yaw_full_flips']/info['elapsed_s'])
            if her_result:result['her']=her_result
            if exploration:result['exploration']=dict(exploration.last)
            append(folder/'episodes.jsonl',result);write(folder/'status.json',result);print(json.dumps(result),flush=True)
            if episode%cfg['checkpoint_every_episodes']==0 or promoted or episode==args.episodes:
                reason='promotion' if promoted else 'completed' if episode==args.episodes else 'periodic'
                saved=checkpoint(latest,agent,replay,curriculum,episode,steps,receipt['fingerprint'],reason=reason,segment=segment,extras=extras)
                if promoted:runtime_event(folder,'promotion_committed',segment=segment,episode=episode,steps=steps,
                    progress=curriculum.progress(),promotion=curriculum.last_promotion,checkpoint=saved)
            runtime_event(folder,'progress',segment=segment,episode=episode,steps=steps,updates=agent.updates,progress=curriculum.progress())
            if pause_requested(folder,segment):
                checkpoint(latest,agent,replay,curriculum,episode,steps,receipt['fingerprint'],reason='pause',segment=segment,extras=extras)
                runtime_event(folder,'training_paused',segment=segment,pid=os.getpid(),episode=episode,steps=steps,progress=curriculum.progress())
                return
            if episode%100==0:
                torch.save(dict(agent=agent.state_dict(),contract=receipt['fingerprint'],episode=episode),folder/f'policy_{episode:06d}.pt')
            if route_probe_due(episode,cfg):route_diagnostic()
            if main_probe_due(episode,curriculum,cfg) and finish_if_main_passed():return
        runtime_event(folder,'training_completed',segment=segment,pid=os.getpid(),episode=episode,steps=steps,
            updates=agent.updates,progress=curriculum.progress(),reason='episode_budget_exhausted')
    except BaseException as exc:
        # Incomplete episode transitions are retained; resume starts a NEW case.
        saved_error=None
        try:checkpoint(latest,agent,replay,curriculum,episode,steps,receipt['fingerprint'],reason='failure',segment=segment,
            last_complete_episode=last_complete_episode,extras=extras,completion=completion)
        except Exception as save_exc:saved_error=repr(save_exc)
        failure=dict(segment=segment,pid=os.getpid(),episode=episode,last_complete_episode=last_complete_episode,steps=steps,
            error=repr(exc),error_type=type(exc).__name__,retryable=retryable_infrastructure_error(exc),checkpoint_error=saved_error)
        write(folder/'failure.json',failure);runtime_event(folder,'training_failed',**failure);raise
    finally:
        try:
            if env:env.__exit__(None,None,None)
        finally:replay.close()

def evaluate(args):
    receipt=require_approval();cfg=config()
    policy_bytes=args.checkpoint.read_bytes()
    saved=torch.load(io.BytesIO(policy_bytes),weights_only=False)
    if saved.get('contract')!=receipt['fingerprint']:raise ValueError('Policy belongs to another accepted version')
    agent=TD3(cfg);agent.load_state_dict(saved['agent']);agent.actor.eval();model_hash=hashlib.sha256(policy_bytes).hexdigest()
    cases=read(OUT/'prepared'/(args.suite+'_cases.json'))
    folder=OUT/'evaluations'/(args.suite+'_'+model_hash[:12])
    if folder.exists():raise FileExistsError('Existing complete/partial suite; preserve every result and use a separate declared rerun')
    if args.suite=='heldout' and (OUT/'heldout_consumed.json').exists():raise RuntimeError('Heldout suite has been opened; cannot reuse it for model selection')
    folder.mkdir(parents=True)
    (folder/'frozen_policy.pt').write_bytes(policy_bytes)
    if args.suite=='heldout':write(OUT/'heldout_consumed.json',dict(checkpoint=str(args.checkpoint),sha256=model_hash))
    summary=dict(complete=False,suite=args.suite,checkpoint_sha256=model_hash,declared_cases=500,maps={},passed=False)
    try:
        for scene_id,scene_cases in cases.items():
            results=[]
            with StaticEnv(scenes()[scene_id],cfg) as env:
                for case in scene_cases:
                    state,info=env.reset(case);done=False;total=0.;trajectory=[]
                    while not done:
                        action=agent.action(state);state,reward,done,info=env.step(action);total+=reward
                        trajectory.append(dict(reward=reward,info=info))
                    result=dict(case=case,success=info['success'],collision=info['collision'],timeout=info['timeout'],
                        route_violation=info['route_violation'],return_raw=total,elapsed_s=info['elapsed_s'])
                    write(folder/(case['id']+'.json'),dict(result=result,trajectory=trajectory));results.append(result)
                    append(folder/'cases.jsonl',result);print(json.dumps(dict(scene=scene_id,**result)),flush=True)
            summary['maps'][scene_id]=dict(cases=len(results),success=sum(r['success'] for r in results),
                collisions=sum(r['collision'] for r in results),timeouts=sum(r['timeout'] for r in results),
                route_violations=sum(r['route_violation'] for r in results))
            write(folder/'summary.json',summary)
        summary['complete']=True;summary['passed']=all(v['cases']==100 and v['success']==100 and v['collisions']==v['timeouts']==v['route_violations']==0 for v in summary['maps'].values())
        write(folder/'summary.json',summary)
    except BaseException as exc:
        summary['infrastructure_or_execution_error']=repr(exc);write(folder/'summary.json',summary);raise

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['status','train','evaluate'])
    p.add_argument('--resume',action='store_true');p.add_argument('--episodes',type=int,default=10000)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--suite',choices=['development','confirmation','heldout'],default='development')
    args=p.parse_args()
    if args.mode=='train':train(args)
    elif args.mode=='evaluate':
        if not args.checkpoint:p.error('--checkpoint is required')
        evaluate(args)
    else:print(json.dumps(dict(schema=SCHEMA,observation_size=SIZE,map_approved=(OUT/'map_approval.json').exists(),
        training_started=(OUT/'training/episodes.jsonl').exists(),prepared=(OUT/'prepared/initial.pt').exists(),
        archive=str(config()['archive_root']),output=str(OUT)),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
