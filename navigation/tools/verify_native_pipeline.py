"""Exercise the real 60 Hz environment without training or evaluation suites."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from paths import OUT
import native_runtime
native_runtime.SESSION_LOG_ROOT=OUT/'native_pipeline_060/logs'
from environment import StaticEnv,scenes
from run import config
from agent import TD3
from hindsight import Hindsight
from observation import SIZE,SCHEMA

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')

def main():
    dest=OUT/'native_pipeline_060';dest.mkdir(exist_ok=True)
    if (dest/'summary.json').exists():raise FileExistsError('Preserve completed native evidence')
    cfg=config();agent=TD3(cfg)
    initial=OUT/'prepared/initial.pt';initial_sha=hashlib.sha256(initial.read_bytes()).hexdigest()
    agent.load_state_dict(torch.load(initial,weights_only=True));assert agent.updates==0
    table=json.loads((OUT/'prepared/start_pools.json').read_text())['ep300_start_table']
    results=[];her_terminal=[];max_action_error=0.
    with StaticEnv(scenes()['main'],cfg) as env:
        env.record_her=True;her=Hindsight(cfg)
        write(dest/'identity.json',dict(native_physics=True,waves=1.,ue_pid=env.lake.proc.pid,
            schema=SCHEMA,initial_sha256=initial_sha,training_started=False))
        for stage in range(8):
            case=dict(table['levels'][stage][0] if stage<7 else table['official'],
                official=stage==7,phase_s=.31,stage=stage)
            case.setdefault('yaw_deg',case.get('bearing_to_goal_deg',-45.))
            state,info=env.reset(case);transitions=[];rows=[]
            for j in range(20):
                request=agent.constrain(state,[.6,.3 if j//5%2==0 else -.3])
                with torch.no_grad():expected=agent.execute(torch.tensor(state)[None,:],torch.tensor(request)[None,:])[0].numpy()
                before=info;n,reward,done,info=env.step(request)
                subs=info.pop('_her_substeps')
                error=float(np.max(abs(expected-np.asarray(info['action']))));max_action_error=max(max_action_error,error)
                assert error<1e-6 and n.shape==(SIZE,) and np.isfinite(n).all()
                np.testing.assert_allclose(n[35:37]*[.6,.45],info['action'],atol=1e-7)
                for snap in subs:
                    np.testing.assert_allclose(snap['observation'][35:37]*[.6,.45],info['action'],atol=1e-7)
                transitions.append(her.collect(state,info['action'],reward,n,before,info,subs))
                rows.append(dict(action=info['action'],reward=reward,observation=n.tolist(),info=info))
                state=n
                if done:break
            assert not info['collision']
            goal=np.asarray(transitions[-1]['after']['position'])
            if np.linalg.norm(goal-transitions[0]['before']['position'])>.5:
                relabeled=her.relabel(transitions,goal)
                assert relabeled and relabeled[-1]['success'] and relabeled[-1]['discount']==0
                her_terminal.append(dict(stage=stage,transitions=len(relabeled),ticks=relabeled[-1]['ticks']))
            record=dict(stage=stage,case=case,decisions=len(rows),collision=info['collision'],native_data=rows)
            write(dest/f'stage_{stage}.json',record)
            results.append(dict(stage=stage,decisions=len(rows),collision=info['collision']))
        # Deliberately short task horizon checks partial 3/6 final ticks.
        case=dict(table['official'],official=True,phase_s=0.)
        state,_=env.reset(case);env.deadline=.25
        state=env._observation(env.lake.state['USV_01'])
        while True:
            n,_,done,info=env.step(agent.constrain(state,[0.,0.]));state=n
            if done:break
        assert info['timeout'] and info['terminated'] and not info['truncated']
        assert info['discount']==0 and info['reward_terms']['timeout']==-30 and n[39]==0
        assert len(info['physics_trace'])==3
        info.pop('_her_substeps',None);write(dest/'timeout.json',dict(observation=n.tolist(),info=info))
    assert hashlib.sha256(initial.read_bytes()).hexdigest()==initial_sha and agent.updates==0
    summary=dict(passed=True,native_physics=True,waves=1.,training_started=False,optimizer_updates=0,
        observation_size=SIZE,stages=results,execution_projection_max_error=max_action_error,
        native_her_first_hit_cases=her_terminal,timeout_discount=0,timeout_penalty=-30,
        timeout_physics_ticks=3,initial_model_unchanged=True,validation_cases_used=False)
    write(dest/'summary.json',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
