"""Verify the EP974 Critic/replay/route continuation without changing control."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from paths import ROOT,OUT
from observation import SIZE,SCHEMA
from agent import TD3
from curriculum import Curriculum
from replay import Replay
from contract import sha

def tensor_hash(state):
    h=hashlib.sha256()
    for key,value in sorted(state.items()):
        h.update(key.encode());h.update(str(value.dtype).encode())
        h.update(value.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def verify_continuation(cfg,tests):
    archive=Path(cfg['archive_root']);parent=Path(cfg['lineage']['parent_run'])
    manifest=json.loads((archive/'archive_manifest.json').read_text(encoding='utf-8'))
    assert sha(archive/'latest.pt')==manifest['checkpoint']['sha256']
    assert sha(parent/'training/latest.pt')==manifest['checkpoint']['sha256']
    frozen=['lake/pd.py','observation.py','environment.py','reward.py','exploration.py',
            'action_constraints.py','sensors/lidar.py','lake/hull.py','lake/scenario.py']
    assert all(sha(ROOT/p)==sha(archive/'source_snapshot'/p) for p in frozen)
    prior=json.loads((archive/'source_snapshot/configs/training.json').read_text(encoding='utf-8'))
    for key in ('control','reward','exploration','action_constraints','her','waves',
                'training_maps','validation_only_maps','gamma','timeout_mode','action_low','action_high'):
        assert cfg[key]==prior[key],key
    assert cfg['training_maps']==['main'] and SIZE==40
    assert cfg['curriculum']['recent_window']==40 and cfg['curriculum']['promote_max_collisions']==2
    assert cfg['curriculum']['all_scenes_static'] and cfg['dynamic_reward_enabled'] is False
    cases={}
    for p in (parent/'prepared').glob('*_cases.json'):
        assert sha(OUT/'prepared'/p.name)==sha(p),p.name
        cases[p.name]=sha(p)
    assets=json.loads((parent/'prepared/review_contract.json').read_text())['files']
    assets={p:h for p,h in assets.items() if Path(p).suffix.lower() in ('.umap','.uasset')}
    assert assets and all(sha(Path(p))==h for p,h in assets.items())
    native=json.loads((parent/'pd_review_060/summary.json').read_text())
    identity=json.loads((parent/'pd_review_060/identity.json').read_text())
    for p in ('lake/pd.py','action_constraints.py','environment.py','observation.py','reward.py'):
        assert sha(ROOT/p)==identity['active_source_sha256'][p]
    assert native['native_physics'] and len(native['results'])==20 and native['waves']==1
    assert all(v['collisions']==0 and v['speed_peak']<.62 and v['yaw_abs_peak']<.5 for v in native['results'])
    assert all(v['stopped'] for v in native['results'] if v['case']=='brake')
    baseline=json.loads((OUT/'comparison/baseline_ep974/route_diagnostics/episode_000974/summary.json').read_text())
    assert baseline['complete'] and baseline['cases']==8 and not baseline['exploration']
    original=torch.load(archive/'latest.pt',weights_only=False,map_location='cpu')
    data=torch.load(OUT/'calibration_anchor/calibrated_continuation.pt',weights_only=False,map_location='cpu')
    assert data['episode']==original['episode']==974 and data['steps']==original['steps']
    assert data['replay']['size']==original['replay']['size']
    for name in ('states','actions','rewards','next_states','discounts','transition_ids','source','episode'):
        assert torch.equal(data['replay']['core'][name],original['replay']['core'][name]),name
    assert tensor_hash(data['agent']['actor'])==tensor_hash(original['agent']['actor'])
    assert data['curriculum']['stage']==original['curriculum']['stage']==5
    assert data['curriculum']['recent']==[]
    assert data['agent']['td3_config']==cfg['td3']
    agent=TD3(cfg);agent.load_state_dict(data['agent'])
    pools=json.loads((OUT/'prepared/start_pools.json').read_text())
    curriculum=Curriculum(cfg,pools);curriculum.load_state_dict(data['curriculum'])
    assert curriculum.progress()['window_size']==40 and curriculum.progress()['maximum_collisions']==2
    replay=Replay(OUT/'migration/preflight_replay',cfg['replay_capacity'],cfg['seed'],
        success_fraction=.2,success_capacity=cfg['successful_replay']['capacity'],success_episodes=12,
        learning=cfg['replay_learning'])
    replay.load_state_dict(data['replay'])
    tensors=replay.sample_training(512)
    assert all(torch.isfinite(t).all() for t in tensors)
    assert replay.last_sample['unique']==512 and replay.last_sample['duplicate_count']==0
    assert replay.last_sample['terminal_counts']['collision']>=16
    assert replay.last_sample['successful_detour_reserved']==128
    assert replay.last_sample['n_step_max']==10
    summary=json.loads((OUT/'calibration_anchor/summary.json').read_text())
    assert summary['actor_hash_before']==summary['actor_hash_after']
    assert all(v['mae']<8 for v in summary['after'].values()),summary['after']
    initial=torch.load(OUT/'prepared/initial.pt',weights_only=False)
    assert initial['updates']==0 and initial['schema']==SCHEMA and initial['td3_config']==cfg['td3']
    return dict(passed=True,tests_run=tests,mode='continue_EP974_critic_replay_routes',
        parent_checkpoint_sha256=manifest['checkpoint']['sha256'],parent_episode=974,
        parent_steps=data['steps'],replay_size=data['replay']['size'],actor_preserved_before_online_training=True,
        unchanged_source_files=frozen,observation_size=SIZE,schema=SCHEMA,
        training_maps=['main'],validation_maps_not_used_for_learning=True,
        original_validation_case_hashes=cases,native_assets_unchanged=len(assets),
        native_control_evidence_reused_from=str(parent/'pd_review_060'),
        native_baseline_probe=baseline,calibration=summary,replay_sample=replay.last_sample,
        curriculum=curriculum.progress(),training_started=False,acceptance_target_achieved=False)
