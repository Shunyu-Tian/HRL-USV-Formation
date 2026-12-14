"""Evaluation with physical-contact termination and complete native trajectories."""
import gzip
import json
import time
import numpy as np
import torch
from .native_contact import NativeContactMetrics

def evaluate(trainer,backend,out,episodes):
    results=[];metric=None;stream=None
    original_reset,original_step=backend.reset,backend.step
    def emit(frame):
        stream.write(json.dumps(dict(time_s=frame.time_s,
            states=np.column_stack((frame.snapshot.positions,frame.snapshot.headings,frame.snapshot.body_velocities)).tolist(),
            static_center_distances_m=frame.obstacle_distances.tolist(),contacts=frame.contacts.tolist(),
            evaluation_edges=metric.topology.edges),allow_nan=False)+'\n')
    def reset(seed):
        nonlocal metric
        frame=original_reset(seed)
        metric=NativeContactMetrics(trainer.config['mission'],frame,dynamic=True,
            sample_path=out/f'samples_10hz_ep_{len(results)+1:04d}.jsonl')
        trainer.navigation.apf.reset();emit(frame);return frame
    def step(refs):
        frame=original_step(refs);metric.update(frame);emit(frame);return frame
    backend.reset,backend.step=reset,step
    original_act=trainer.act
    def act(state,explore=True):
        metric.set_topology(trainer.env.frame,state.topology)
        return original_act(state,explore=False)
    trainer.act=act
    before={k:v.clone() for k,v in trainer.agent.actor.state_dict().items()}
    with (out/'episodes.jsonl').open('w',encoding='utf-8') as records:
        for ep in range(1,episodes+1):
            start=time.perf_counter();failure=False
            with gzip.open(out/f'physics_ep_{ep:04d}.jsonl.gz','wt',encoding='utf-8') as stream:
                try:
                    outcome=trainer.run_episode(train=False,seed=141+ep)
                    failure=outcome.get('infeasible_waypoint',False)
                except RuntimeError as e:
                    if 'No waypoint satisfies' not in str(e):raise
                    failure=True
            result=dict(episode=ep,**metric.result(),algorithm_failure=bool(failure),
                wall_seconds=time.perf_counter()-start,training_updates=trainer.agent.updates)
            assert all(torch.equal(v,before[k]) for k,v in trainer.agent.actor.state_dict().items())
            result['normalized_formation_error_percent']=result['formation_error_time_average_m']/5*100
            results.append(result);records.write(json.dumps(result,allow_nan=False)+'\n');records.flush()
    (out/'summary.json').write_text(json.dumps(dict(episodes=len(results),successes=sum(r['success'] for r in results),
        collisions=sum(r['collision'] for r in results),algorithm_failures=sum(r['algorithm_failure'] for r in results),
        frozen_actor_verified=True),indent=2)+'\n',encoding='utf-8')
