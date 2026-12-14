"""Exercise completion, interrupted probes and the validation-only handoff."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from test_ep300_restore import CFG,OUT,ROOT,fake_env,obs
import run
from agent import TD3
from curriculum import Curriculum
from checkpoint_io import load
from completion import candidate_proof,verified_candidate
from contract import sha

spec=importlib.util.spec_from_file_location('tested_supervisor',ROOT.parent/'static_v20_monitor/supervise.py')
supervisor=importlib.util.module_from_spec(spec);spec.loader.exec_module(supervisor)


class FakeTrainingEnv:
    def __init__(self,scene,config):
        self.goal=np.array([.52,0.]);self.field=None;self.lake=None;self.record_her=True
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def reset(self,case):
        self.inner=fake_env(goal=(.52,0.));self.lake=self.inner.lake
        return self.inner._observation(self.lake.state['USV_01']),self.inner._info(self.lake.state['USV_01'])
    def step(self,action):return self.inner.step(action)


class FinalStageCurriculum(Curriculum):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.stage=7


def passing_probe(agent,env,folder,episode,contract):
    # Synthetic pass is only used in temporary unit-test directories.
    dest=folder/'main_development'/f'episode_{episode:06d}'
    dest.mkdir(parents=True,exist_ok=True);policy=dest/'frozen_policy.pt'
    torch.save(dict(agent=agent.state_dict(),episode=episode,contract=contract),policy)
    summary=dict(episode=episode,contract=contract,checkpoint=str(policy),checkpoint_sha256=sha(policy),
                 cases=100,success=100,collisions=0,timeouts=0,route_violations=0,main100_passed=True,
                 validation_maps_used=False,training_updates_during_probe=0)
    run.write(dest/'summary.json',summary);return summary


class CompletionTests(unittest.TestCase):
    def setup_run(self,out):
        (out/'prepared').mkdir()
        for name in ('initial.pt','start_pools.json'):
            (out/'prepared'/name).write_bytes((OUT/'prepared'/name).read_bytes())
        cfg=deepcopy(CFG)
        cfg.update(replay_capacity=128,batch_size=2,learning_starts=2,actor_starts=2,
                   warmup_steps=0,main_probe_every_episodes=3)
        cfg['successful_replay']['capacity']=60
        cfg['curriculum']['route_sampling']['enabled']=False
        cfg['route_diagnostic_every_episodes']=0
        run.write(out/'map_approval.json',dict(fingerprint='fixture'))
        return cfg

    def train(self,out,cfg,resume=False,probe=passing_probe):
        with patch.object(run,'OUT',out),patch.object(run,'StaticEnv',FakeTrainingEnv),\
             patch.object(run,'Curriculum',FinalStageCurriculum),patch.object(run,'probe_main',side_effect=probe),\
             patch('builtins.print'):
            run._train(SimpleNamespace(resume=resume,episodes=12),{'fingerprint':'fixture'},cfg)

    def test_pass_stops_at_checkpoint_then_validates_identical_weights(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);cfg=self.setup_run(out);self.train(out,cfg)
            saved,_=load(out/'training/latest.pt','fixture')
            self.assertEqual(saved['episode'],3)
            self.assertEqual(len(run.completed_lines(out/'training/episodes.jsonl')),3)
            policy,proof=verified_candidate(saved,out/'training')
            self.assertEqual(proof['reason'],'main_100_passed')
            with self.assertRaisesRegex(RuntimeError,'already completed'):
                self.train(out,cfg,resume=True)
            calls=[]
            def evaluate(command,**kwargs):
                self.assertEqual(command[4],'evaluate')
                self.assertNotIn('train',command)
                suite=command[-1];p=Path(command[command.index('--checkpoint')+1]);calls.append((suite,sha(p)))
                run.write(out/'evaluations'/f'{suite}_{sha(p)[:12]}'/'summary.json',
                          dict(complete=True,passed=True,checkpoint_sha256=sha(p)))
                return 0
            with patch.object(supervisor,'RUN',out),patch.object(supervisor,'FOLDER',out/'training'),\
                 patch.object(supervisor.subprocess,'call',side_effect=evaluate),patch('builtins.print'):
                self.assertEqual(supervisor.next_action(saved,cfg),'validate')
                supervisor.validate_final(cfg)
                supervisor.validate_final(cfg)  # Completed suites are not repeated.
            self.assertEqual([s for s,_ in calls],['development','confirmation','heldout'])
            self.assertEqual({h for _,h in calls},{sha(policy)})
            corrupted=deepcopy(saved);key=next(iter(corrupted['agent']['actor']))
            corrupted['agent']['actor'][key]=corrupted['agent']['actor'][key]+.1
            with self.assertRaisesRegex(ValueError,'weights differ'):verified_candidate(corrupted,out/'training')

    def test_interrupted_main_probe_resumes_before_next_training_episode(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);cfg=self.setup_run(out)
            with self.assertRaises(TimeoutError):
                self.train(out,cfg,probe=lambda *args:(_ for _ in ()).throw(TimeoutError('fixture transport')))
            before,_=load(out/'training/latest.pt','fixture')
            self.assertEqual(before['last_complete_episode'],3)
            self.train(out,cfg,resume=True)
            after,_=load(out/'training/latest.pt','fixture')
            self.assertEqual(after['episode'],3);self.assertEqual(after['steps'],before['steps'])
            self.assertEqual(after['agent']['updates'],before['agent']['updates'])
            self.assertEqual(after['replay']['size'],before['replay']['size'])
            verified_candidate(after,out/'training')

    def test_validation_failure_stops_and_does_not_open_heldout(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);cfg=self.setup_run(out);self.train(out,cfg)
            calls=[]
            def evaluate(command,**kwargs):
                suite=command[-1];p=Path(command[command.index('--checkpoint')+1]);calls.append(suite)
                run.write(out/'evaluations'/f'{suite}_{sha(p)[:12]}'/'summary.json',
                          dict(complete=True,passed=False,checkpoint_sha256=sha(p)))
                return 0
            before=sha(out/'training/latest.pt')
            with patch.object(supervisor,'RUN',out),patch.object(supervisor,'FOLDER',out/'training'),\
                 patch.object(supervisor.subprocess,'call',side_effect=evaluate),patch('builtins.print'):
                supervisor.finish_workflow(cfg)
            self.assertEqual(calls,['development'])
            self.assertFalse((out/'heldout_consumed.json').exists())
            self.assertEqual(sha(out/'training/latest.pt'),before)
            events=run.completed_lines(out/'training/supervisor_events.jsonl')
            self.assertEqual(events[-1]['state'],'acceptance_target_not_met')

    def test_budget_is_not_a_success_and_final_probe_can_recover(self):
        with tempfile.TemporaryDirectory() as d,patch('builtins.print'):
            out=Path(d);cfg=deepcopy(CFG);cfg['maximum_episodes']=10000
            saved=dict(episode=10000,curriculum={'stage':2})
            with patch.object(supervisor,'FOLDER',out):
                self.assertEqual(supervisor.next_action(saved,cfg),'budget_exhausted')
                saved['curriculum']['stage']=7
                self.assertEqual(supervisor.next_action(saved,cfg),'train')
                run.write(out/'main_development/episode_010000/summary.json',dict(main100_passed=False))
                self.assertEqual(supervisor.next_action(saved,cfg),'budget_exhausted')

    def test_real_probe_keeps_committed_cases_and_failures(self):
        class ProbeEnv:
            def __init__(self):
                self.record_her=True;self.resets=[];self.fail_at=11;self.bad_case=None
            def reset(self,case):
                self.case=case['id'];self.resets.append(self.case)
                if self.case==self.fail_at:raise TimeoutError('fixture interrupted case')
                return obs(),{}
            def step(self,action):
                return obs(),0.,True,dict(success=self.case!=self.bad_case,collision=False,
                                          timeout=self.case==self.bad_case,route_violation=False)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);run.write(out/'prepared/development_cases.json',
                                 {'main':[{'id':str(i)} for i in range(100)]})
            env=ProbeEnv();env.fail_at='11';agent=TD3(CFG);folder=out/'training'
            with patch.object(run,'OUT',out):
                with self.assertRaises(TimeoutError):run.probe_main(agent,env,folder,100,'fixture')
                self.assertTrue(env.record_her and agent.actor.training)
                env.fail_at=None;env.resets=[]
                result=run.probe_main(agent,env,folder,100,'fixture')
                self.assertEqual(env.resets,[str(i) for i in range(11,100)])
                self.assertTrue(result['main100_passed']);self.assertEqual(agent.updates,0)
                env.bad_case='0';env.resets=[]
                failed=run.probe_main(agent,env,folder,200,'fixture')
                self.assertEqual(failed['cases'],10);self.assertEqual(failed['success'],9)
                self.assertFalse(failed['main100_passed'])
                env.bad_case=None;env.resets=[]
                repeated=run.probe_main(agent,env,folder,200,'fixture')
                self.assertEqual(repeated,failed);self.assertEqual(env.resets,[])
                with self.assertRaises(ValueError):candidate_proof(failed,200,'fixture')


if __name__=='__main__':unittest.main(verbosity=2)
