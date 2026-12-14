"""Main training-map probes, independent of promotion and validation suites."""
import json,hashlib,random
from pathlib import Path
import numpy as np
import torch
from completion import same_policy

def due(episode,cfg):
    period=cfg.get('route_diagnostic_every_episodes',0)
    return bool(period and episode>0 and episode%period==0)

def probe(agent,env,folder,episode,contract,cases):
    dest=Path(folder)/'route_diagnostics'/f'episode_{episode:06d}'
    dest.mkdir(parents=True,exist_ok=True);policy=dest/'frozen_policy.pt'
    if policy.exists():
        frozen=torch.load(policy,weights_only=False)
        if frozen['contract']!=contract or not same_policy(frozen['agent'],agent.state_dict()):
            raise ValueError('Diagnostic probe cannot mix models')
    else:torch.save(dict(agent=agent.state_dict(),episode=episode,contract=contract),policy)
    rng=(torch.get_rng_state(),np.random.get_state(),random.getstate())
    training=agent.actor.training;her=env.record_her;results=[];agent.actor.eval();env.record_her=False
    def write(path,data):
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
        temp.replace(path)
    try:
        for case in cases:
            path=dest/(case['probe_id']+'.json')
            if path.exists():
                prior=json.loads(path.read_text(encoding='utf-8'))
                if prior['case']!=case:raise ValueError('Diagnostic start changed')
                result=prior['result']
            else:
                s,info=env.reset(case);done=False;rows=[]
                while not done:
                    a=agent.action(s)
                    with torch.no_grad():q1,q2=agent.critic(torch.as_tensor(s)[None,:],torch.as_tensor(a)[None,:])
                    n,r,done,info=env.step(a)
                    rows.append(dict(q1=float(q1[0,0]),q2=float(q2[0,0]),reward=r,info=info));s=n
                g=0.
                for row in reversed(rows):g=row['reward']*agent.cfg['reward_scale']+row['info']['discount']*g
                result=dict(probe_id=case['probe_id'],route_class=case['route_class'],route_family=case['route_family'],
                    success=info['success'],collision=info['collision'],timeout=info['timeout'],
                    elapsed_s=info['elapsed_s'],end_distance_m=info['euclidean_distance_m'],
                    q_start=rows[0]['q1'],discounted_return_start=g,
                    return_raw=sum(row['reward'] for row in rows))
                write(path,dict(case=case,result=result,trajectory=rows))
            results.append(result)
    finally:
        agent.actor.train(training);env.record_her=her
        torch.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2])
    summary=dict(complete=True,episode=episode,cases=len(results),success=sum(r['success'] for r in results),
        collision=sum(r['collision'] for r in results),timeout=sum(r['timeout'] for r in results),
        results=results,training_updates_during_probe=0,exploration=False,validation_maps_used=False,
        acceptance=False,checkpoint_sha256=hashlib.sha256(policy.read_bytes()).hexdigest())
    write(dest/'summary.json',summary);write(Path(folder)/'latest_route_probe.json',summary)
    return summary
