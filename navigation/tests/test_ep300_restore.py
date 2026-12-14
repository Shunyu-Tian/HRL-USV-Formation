"""Behavioral regression checks for the restored training contract."""
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from observation import SIZE,SCHEMA,GOAL,PREVIOUS_ACTION,REMAINING_TIME,encode,goal_feature
from action_constraints import constrain_numpy,project_numpy,project_torch
from agent import TD3
from reward import calculate,potential
from curriculum import Curriculum
from replay import Replay
from hindsight import Hindsight
from exploration import CorrelatedNoise
from environment import StaticEnv
from lake.pd import HeadingHoldController
from paths import OUT
CFG=json.loads((ROOT/'configs/training.json').read_text(encoding='utf-8'))
# These are regression fixtures for the legacy fixed-goal sampler. The active
# spatial curriculum has its own tests; keep both contracts covered.
CFG['curriculum'].pop('spatial_tasks',None)
CFG['curriculum'].pop('route_focus',None)
CFG['curriculum'].update(window_change_from_stage=5,relaxed_promote_success=.8)
torch.set_num_threads(2)

def obs(previous=(0.,0.),remaining=30.):
    return encode(np.full(30,10.),[3.,1.],0.,.2,.1,[0.,0.],previous,remaining)

def fake_env(deadline=.1,goal=(10.,0.)):
    env=StaticEnv.__new__(StaticEnv)
    env.scene={'id':'main'};env.config=CFG;env.goal=np.array(goal);env.field=SimpleNamespace(query=lambda p:(50.,'test'))
    env.gates=[];env.gate_index=0;env.done=False;env.elapsed=0.;env.steps=0;env.deadline=deadline
    env.controller=HeadingHoldController(None,0.,yaw_rate_deg_s=0.)
    env.previous_action=np.zeros(2);env.scan_m=np.full(30,10.);env.minimum_m=env.scan_m.copy()
    env.scan_age_ticks=0;env.gps=np.zeros(2);env.yaw=0.;env.acceleration=np.zeros(2)
    env.last_position=np.zeros(2);env.record_her=True
    d=np.zeros(18);d[3]=.2;d[14]=.1
    class Lake:
        def __init__(self):self.state={'USV_01':{'Dynamics':d,'Collision':[False]}}
        def step(self,commands):
            d[6]+=.01
            return self.state
    env.lake=Lake()
    env._receive=lambda state:setattr(env,'gps',state['Dynamics'][6:8].copy())
    return env

class ObservationActionTests(unittest.TestCase):
    def test_goal_range_direction_and_history(self):
        s=obs((.3,-.225),30)
        self.assertEqual(s.shape,(40,));np.testing.assert_allclose(s[35:37],[.5,-.5])
        self.assertAlmostEqual(s[39],.1)
        for xy in [(3,1),(-3,1),(-3,-1),(3,-1)]:
            f=goal_feature(xy,0);self.assertAlmostEqual(np.linalg.norm(f[1:]),1.,places=6)
            np.testing.assert_allclose(f[1:]/np.linalg.norm(f[1:]),np.array(xy)/np.linalg.norm(xy),rtol=1e-6)
    def test_numpy_torch_projection_and_no_lidar_caps(self):
        rng=np.random.default_rng(77)
        states=np.stack([obs(rng.uniform([0,-.45],[.6,.45])) for _ in range(1000)])
        actions=rng.uniform([-1,-1],[1,1],(1000,2)).astype(np.float32)
        expected=np.stack([project_numpy(s[35:37]*[.6,.45],a) for s,a in zip(states,actions)])
        actual=project_torch(torch.tensor(states),torch.tensor(actions)).numpy()
        np.testing.assert_allclose(expected,actual,atol=1e-7)
        near=obs((.6,0));far=near.copy();near[:30]=-1;far[:30]=0
        np.testing.assert_equal(constrain_numpy(near,[.6,0]),constrain_numpy(far,[.6,0]))
        self.assertAlmostEqual(float(project_numpy([.6,0],[.6,0])[0]),.6,places=6)
    def test_actor_envelope_and_exploration_reprojection(self):
        a=TD3(CFG);s=np.stack([obs((0,0)),obs((.6,.45)),obs((.3,-.45))])
        with torch.no_grad():actions=a.actor(torch.tensor(s)).numpy()
        previous=s[:,35:37]*[.6,.45]
        self.assertTrue(np.all(abs(actions-previous)<=[.140001,.090001]))
        for row in s:
            command=a.constrain(row,[100,-100])
            self.assertTrue(np.all(abs(command-row[35:37]*[.6,.45])<=[.140001,.090001]))
    def test_native_step_next_history_and_timeout_terminal(self):
        env=fake_env();n,r,done,info=env.step(np.array([.6,.45],np.float32))
        self.assertTrue(done and info['timeout'] and info['terminated'])
        self.assertFalse(info['truncated']);self.assertEqual(info['discount'],0)
        self.assertEqual(info['reward_terms']['timeout'],-30)
        np.testing.assert_allclose(info['action'],[.2,.14],atol=1e-7)
        np.testing.assert_allclose(n[35:37]*[.6,.45],info['action'],atol=1e-7)
        for tick in info['_her_substeps']:
            np.testing.assert_allclose(tick['observation'][35:37]*[.6,.45],info['action'],atol=1e-7)
        self.assertEqual(n[39],0)
        self.assertAlmostEqual(info['distance_m'],9.94);self.assertEqual(info['geodesic_distance_m'],50.)
    def test_native_step_partial_terminal_priority(self):
        env=fake_env(deadline=.1,goal=(.52,0.))
        _,_,done,info=env.step(np.array([.6,0],np.float32))
        self.assertTrue(done and info['success']);self.assertFalse(info['timeout'])
        self.assertLess(len(info['physics_trace']),6);self.assertEqual(info['discount'],0.)
    def test_pd_reference_immediate_bounds_and_input_rejection(self):
        ctl=HeadingHoldController(None,0.,yaw_rate_deg_s=0.);d=np.zeros(18)
        for u,r in [(.6,.45),(0,-.45),(.3,0)]:
            ctl.set_velocity_target(u,math.degrees(r));cmd=ctl.update(d)
            self.assertAlmostEqual(ctl.speed_reference,min(u,.6));self.assertAlmostEqual(ctl.yaw_rate_reference,r)
            self.assertTrue(-8<=cmd.left_n<=12 and -8<=cmd.right_n<=12)
        self.assertFalse(hasattr(ctl,'speed_integral'));self.assertFalse(hasattr(ctl,'emergency_speed_cap'))
        with self.assertRaises(ValueError):ctl.set_velocity_target(.3,math.degrees(.46))
        with self.assertRaises(ValueError):ctl.update(np.full(18,np.nan))

class RewardHerTests(unittest.TestCase):
    def test_old_reward_formula_current_units(self):
        b=dict(distance_m=3.,min_clearance_m=2.,yaw_rate_rad_s=0)
        n=dict(distance_m=2.8,min_clearance_m=1.3,yaw_rate_rad_s=.225)
        r=calculate(b,n,.1,discount=.999,action=[.3,.225],previous_action=[.15,0],config=CFG['reward'])
        self.assertAlmostEqual(r['goal_progress'],2)
        self.assertAlmostEqual(r['time'],-.05)
        self.assertAlmostEqual(r['yaw'],-.0025)
        self.assertAlmostEqual(r['action_change'],-.05*math.hypot(.25,.5))
        self.assertAlmostEqual(r['static_potential'],.5*(potential(2)-potential(1.3)))
        terminal=calculate(b,n,.1,discount=0,collision=True,action=[.3,.225],previous_action=[.15,0])
        self.assertEqual(terminal['collision'],-300)
        self.assertEqual(terminal['static_potential'],r['static_potential'])
        with self.assertRaises(ValueError):calculate(b,n,.1,discount=.999,timeout=True,action=[0,0],previous_action=[0,0])
    def test_goal_radius_progress_clips(self):
        b=dict(distance_m=.6,min_clearance_m=10,yaw_rate_rad_s=0);n=dict(b,distance_m=.1)
        r=calculate(b,n,.1,discount=0,success=True,action=[0,0],previous_action=[0,0])
        self.assertAlmostEqual(r['goal_progress'],1.)
    def test_her_first_hit_and_non_goal_features(self):
        env=fake_env(deadline=2.);s=env._observation(env.lake.state['USV_01']);before=env._info(env.lake.state['USV_01'])
        n,r,_,info=env.step(np.array([.14,.09],np.float32))
        h=Hindsight(CFG);episode=[h.collect(s,info['action'],r,n,before,info,info['_her_substeps'])]
        transitions=h.relabel(episode,np.array([.54,0.]))
        self.assertEqual(len(transitions),1);t=transitions[0]
        self.assertTrue(t['success']);self.assertLess(t['ticks'],6);self.assertEqual(t['discount'],0)
        mask=np.ones(SIZE,bool);mask[GOAL]=False
        np.testing.assert_equal(t['s'][mask],s[mask])
        np.testing.assert_allclose(t['n'][35:37]*[.6,.45],info['action'],atol=1e-7)
        self.assertAlmostEqual(t['terms']['time'],-.5*t['ticks']/60)
        self.assertEqual(t['terms']['success'],300)

class ReplayLearningTests(unittest.TestCase):
    def make_replay(self,folder):
        replay=Replay(folder,capacity=1600,success_capacity=500)
        for episode in range(1,12):
            replay.begin_episode(episode)
            for j in range(100):
                state=obs((.5,0));state[0]=episode/20;state[1]=j/100
                outcome=('success' if episode==1 else 'timeout') if j==99 else 'ordinary'
                replay.add(state,[.5,0],.1,state,0. if j==99 else .999,0,outcome=outcome)
            replay.finish_episode('success' if episode==1 else 'timeout',100)
        return replay
    def test_old_success_topup_unique_and_her_cap(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.make_replay(d);r.sample(512)
            self.assertEqual(r.last_sample['duplicate_count'],0);self.assertEqual(len(set(r.core.last_transition_ids)),512)
            self.assertGreaterEqual(r.last_sample['real_success'],100)  # Only 100 real successful rows exist.
            self.assertFalse(r.can_add_her(1000))
            r.begin_episode(12)
            for j in range(300):self.assertTrue(r.add(obs(),[.1,0],0,obs(),.999,0,source=1))
            self.assertLessEqual(r.stats()['her_pool_fraction'],.25)
            with self.assertRaises(ValueError):r.add(obs(),[0,0],0,obs(),.999,1)
    def test_replay_checkpoint_exact_rng_and_archive(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.make_replay(d);buffer=io.BytesIO();torch.save(r.state_dict(),buffer);buffer.seek(0)
            copy=Replay(d,capacity=1600,success_capacity=500)
            copy.load_state_dict(torch.load(buffer,weights_only=False))
            expected=r.sample(512);actual=copy.sample(512)
            for a,b in zip(expected,actual):torch.testing.assert_close(a,b,rtol=0,atol=0)
            self.assertEqual(r.last_sample,copy.last_sample)
    def test_td3_warmup_projection_losses_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.make_replay(d);a=TD3(CFG)
            before=deepcopy(a.actor.state_dict())
            for _ in range(2):metrics=a.update(r,512,allow_actor=False)
            for key in before:torch.testing.assert_close(before[key],a.actor.state_dict()[key],rtol=0,atol=0)
            for _ in range(6):metrics=a.update(r,512)
            self.assertIn('actor_logit_regularizer',metrics)
            for key in ['actor_temporal_yaw','actor_spatial_yaw','actor_success_imitation']:self.assertNotIn(key,metrics)
            self.assertEqual(a.critic_optimizer.param_groups[0]['lr'],CFG['td3']['critic_learning_rate'])
            self.assertTrue(all(math.isfinite(metrics[k]) for k in ['critic_loss','actor_loss','actor_gradient_norm']))
            b=TD3(CFG);b.load_state_dict(deepcopy(a.state_dict()))
            np.testing.assert_equal(a.action(obs()),b.action(obs()))
            bad=deepcopy(a.state_dict());bad['schema']='old36'
            with self.assertRaises(ValueError):b.load_state_dict(bad)

class CurriculumNoiseTests(unittest.TestCase):
    def curriculum(self):return Curriculum(CFG,json.loads((OUT/'prepared/start_pools.json').read_text()))
    def test_registered_pools_and_old_sampling(self):
        c=self.curriculum();self.assertEqual(c.progress()['pool_counts'],[60]*7+[1])
        draws=[c.sample() for _ in range(5000)]
        self.assertTrue(all(x['stage'] in (0,1) for x in draws))
        self.assertTrue(.88<sum(x['stage']==0 for x in draws)/len(draws)<.92)
        c.stage=4;draws=[c.sample() for _ in range(5000)]
        self.assertTrue(.63<sum(x['stage']==4 for x in draws)/len(draws)<.67)
        self.assertTrue(.08<sum(x['stage']==5 for x in draws)/len(draws)<.12)
        c.stage=7;draws=[c.sample() for _ in range(5000)]
        self.assertTrue(.58<sum(x['official'] for x in draws)/len(draws)<.62)
    def test_promotion_and_resume_next_case(self):
        c=self.curriculum()
        for i in range(20):
            advanced=c.record({'stage':0},dict(success=i<18,collision=False))
        self.assertTrue(advanced);self.assertEqual(c.stage,1)
        d=self.curriculum();d.load_state_dict(c.state_dict());self.assertEqual(c.sample(),d.sample())
        for i in range(120):c.record({'stage':1},dict(success=i%5!=0,collision=False))
        self.assertEqual(c.stage,2)
        e=self.curriculum()
        for _ in range(150):e.record({'stage':0},dict(success=False,collision=False))
        self.assertEqual(e.stage,0)
    def test_noise_old_physical_schedule_and_resume(self):
        a=CorrelatedNoise(CFG['exploration'])
        np.testing.assert_allclose(a.sigma(0,8),[.25,.25]);np.testing.assert_allclose(a.sigma(7,8),[.06,.05])
        a.apply([.3,0],0,8,2);np.testing.assert_allclose(a.last['physical_std'],[.0625,.0625])
        b=CorrelatedNoise(CFG['exploration']);b.load_state_dict(a.state_dict())
        np.testing.assert_equal(a.apply([.3,0],3,8,8),b.apply([.3,0],3,8,8))
        a.reset();np.testing.assert_equal(a.value,[0,0])

class RunnerIntegrationTests(unittest.TestCase):
    def test_complete_runner_promotes_commits_and_resumes(self):
        """Real runner/TD3/replay/checkpoint paths; deterministic fake physics."""
        import run
        from checkpoint_io import load
        class FakeTrainingEnv:
            def __init__(self,scene,config):
                self.goal=np.array([.52,0.]);self.field=None;self.lake=None;self.record_her=True
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def reset(self,case):
                self.inner=fake_env(goal=(.52,0.));self.lake=self.inner.lake
                return self.inner._observation(self.lake.state['USV_01']),self.inner._info(self.lake.state['USV_01'])
            def step(self,action):return self.inner.step(action)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);(out/'prepared').mkdir()
            (out/'prepared/start_pools.json').write_bytes((OUT/'prepared/start_pools.json').read_bytes())
            (out/'prepared/initial.pt').write_bytes((OUT/'prepared/initial.pt').read_bytes())
            cfg=deepcopy(CFG);cfg.update(replay_capacity=128,batch_size=16,learning_starts=16,
                actor_starts=16,warmup_steps=0,main_development_probe_after_final_stage=False)
            cfg['successful_replay']['capacity']=60
            cfg['curriculum']['route_sampling']['enabled']=False
            cfg['route_diagnostic_every_episodes']=0
            with patch.object(run,'OUT',out),patch.object(run,'StaticEnv',FakeTrainingEnv),patch('builtins.print'):
                run._train(SimpleNamespace(resume=False,episodes=40),{'fingerprint':'fixture'},cfg)
                saved,_=load(out/'training/latest.pt','fixture')
                self.assertEqual(saved['episode'],40);self.assertGreaterEqual(saved['curriculum']['stage'],1)
                self.assertTrue(list((out/'training/handoffs').glob('*.pt')))
                updates=saved['agent']['updates']
                run._train(SimpleNamespace(resume=True,episodes=45),{'fingerprint':'fixture'},cfg)
                resumed,_=load(out/'training/latest.pt','fixture')
                self.assertEqual(resumed['episode'],45);self.assertGreater(resumed['agent']['updates'],updates)
                self.assertEqual(resumed['replay']['episode'],45)
                self.assertTrue(list((out/'training/resumes').glob('*.pt')))
            with patch.object(run,'config',return_value=dict(CFG,training_enabled=False)):
                with self.assertRaisesRegex(RuntimeError,'暂停'):
                    run.train(SimpleNamespace(resume=False,episodes=1))

if __name__=='__main__':unittest.main(verbosity=2)
