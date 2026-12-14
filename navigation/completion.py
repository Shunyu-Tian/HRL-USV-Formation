"""Checks for selecting a main-map candidate without using validation maps."""
from pathlib import Path
import json
import torch
from contract import sha


def same_policy(left, right):
    """Compare the inference weights and the training update that produced them."""
    if any(left[k] != right[k] for k in ('schema', 'observation_size', 'updates', 'td3_config')):
        return False
    for name in ('actor', 'critic', 'actor_target', 'critic_target'):
        if left[name].keys() != right[name].keys():
            return False
        if any(not torch.equal(left[name][key], right[name][key]) for key in left[name]):
            return False
    return True


def passed_main(summary):
    return (
        summary.get('main100_passed') is True
        and summary.get('cases') == summary.get('success') == 100
        and summary.get('collisions') == summary.get('timeouts') == summary.get('route_violations') == 0
        and summary.get('validation_maps_used') is False
        and summary.get('training_updates_during_probe') == 0
    )

def passed_focus(summary):
    results=summary.get('results',[])
    return (summary.get('complete') is True and summary.get('cases')==summary.get('success')==21
            and summary.get('collision')==summary.get('timeout')==0
            and len(results)==21 and len({r.get('probe_id') for r in results})==21
            and {r.get('probe_id') for r in results}==({'gate01_original'}|{f'gate01_phase_{i}' for i in range(4)}|{f'gate01_nearby_{i:02d}' for i in range(16)})
            and all(r.get('success') and not r.get('collision') and not r.get('timeout') for r in results)
            and summary.get('training_updates_during_probe')==0 and summary.get('exploration') is False
            and summary.get('validation_maps_used') is False)


def candidate_proof(summary, episode, contract):
    if not passed_main(summary) or summary.get('episode') != episode or summary.get('contract') != contract:
        raise ValueError('Candidate requires all 100 main-map cases without failures')
    path = Path(summary['checkpoint'])
    if sha(path) != summary['checkpoint_sha256']:
        raise ValueError('Candidate changed after its main-map probe')
    proof=dict(reason='main_100_passed', episode=episode, contract=contract,
                checkpoint=str(path), checkpoint_sha256=summary['checkpoint_sha256'],
                main_probe_summary=str(path.parent / 'summary.json'))
    if summary.get('spatial_probe_summary'):
        spatial_path=Path(summary['spatial_probe_summary']);spatial=json.loads(spatial_path.read_text(encoding='utf-8'))
        if not (spatial.get('complete') and spatial['episode']==episode and spatial['cases']==40 and
                spatial['success']>=36 and spatial['collision']<=2 and spatial['training_updates_during_probe']==0 and
                spatial['validation_maps_used'] is False):raise ValueError('Spatial main-map gate failed')
        spatial_policy=spatial_path.parent/'frozen_policy.pt'
        if sha(spatial_policy)!=spatial['checkpoint_sha256']:raise ValueError('Spatial policy changed')
        a=torch.load(path,weights_only=False);b=torch.load(spatial_policy,weights_only=False)
        if a['contract']!=b['contract'] or not same_policy(a['agent'],b['agent']):raise ValueError('Spatial and official probes used different weights')
        proof['spatial_probe_summary']=str(spatial_path);proof['spatial_checkpoint_sha256']=spatial['checkpoint_sha256']
    if summary.get('focus_probe_summary'):
        focus_path=Path(summary['focus_probe_summary']);focus=json.loads(focus_path.read_text(encoding='utf-8'))
        if not passed_focus(focus) or focus['episode']!=episode:raise ValueError('Gate01 focus gate failed')
        focus_policy=focus_path.parent/'frozen_policy.pt'
        if sha(focus_policy)!=focus['checkpoint_sha256']:raise ValueError('Gate01 policy changed')
        a=torch.load(path,weights_only=False);b=torch.load(focus_policy,weights_only=False)
        if a['contract']!=b['contract'] or not same_policy(a['agent'],b['agent']):raise ValueError('Gate01 and official probes used different weights')
        proof['focus_probe_summary']=str(focus_path);proof['focus_checkpoint_sha256']=focus['checkpoint_sha256']
        proof['focus_cases_sha256']=focus['case_file_sha256']
    return proof


def verified_candidate(saved, training_folder):
    proof = saved.get('training_completion')
    if not proof or proof.get('reason') != 'main_100_passed':
        raise ValueError('Training has not passed the main-map completion gate')
    if saved.get('curriculum',{}).get('spatial_options',{}).get('enabled') and not proof.get('spatial_probe_summary'):
        raise ValueError('Random-goal continuation requires a spatial main-map gate')
    if saved.get('curriculum',{}).get('focus_options',{}).get('enabled'):
        if not proof.get('focus_probe_summary'):raise ValueError('Gate01 continuation requires its strict route gate')
        registered=Path(training_folder).parent/'prepared/gate01_gate_cases.json'
        if sha(registered)!=proof.get('focus_cases_sha256'):raise ValueError('Gate01 registered cases changed')
        focus_path=Path(proof['focus_probe_summary']).resolve()
        if not focus_path.is_relative_to((Path(training_folder)/'gate01_acceptance').resolve()):
            raise ValueError('Gate01 evidence is outside this run')
    policy = Path(proof['checkpoint']).resolve()
    root = (Path(training_folder) / 'main_development').resolve()
    if not policy.is_relative_to(root) or policy.name != 'frozen_policy.pt':
        raise ValueError('Candidate is outside this run')
    summary_path = policy.parent / 'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if candidate_proof(summary, saved['episode'], saved['contract']) != proof:
        raise ValueError('Completion proof differs from the retained main-map result')
    candidate = torch.load(policy, weights_only=False)
    if candidate['contract'] != saved['contract'] or candidate['episode'] != saved['episode']:
        raise ValueError('Candidate checkpoint identity differs')
    if not same_policy(candidate['agent'], saved['agent']):
        raise ValueError('Candidate weights differ from the stopped learner')
    return policy, proof
