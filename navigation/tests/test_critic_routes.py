"""Regression tests for rare anchors, n-step boundaries and route curriculum."""
import tempfile,unittest
from copy import deepcopy
import numpy as np
import torch
from test_ep300_restore import CFG,obs,OUT
from replay import Replay
from agent import TD3
from curriculum import Curriculum
import json
import random
from pathlib import Path
from diagnostics import probe

class CriticRouteTests(unittest.TestCase):
    def replay(self,d,capacity=2000):
        return Replay(d,capacity=capacity,success_capacity=600,
                      learning=dict(enabled=True,n_step=10))
    def episode(self,r,ep,route,outcome,source=0,length=20):
        r.begin_episode(ep,route=route)
        for j in range(length):
            s=obs();n=obs();s[0]=j/100;n[0]=(j+1)/100
            r.add(s,[.2,0],1.,n,0. if j==length-1 else .9,0,source=source,
                  outcome=outcome if j==length-1 else 'ordinary')
        r.finish_episode(outcome,length)
    def test_nstep_exact_return_and_terminal_boundary(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.replay(d);self.episode(r,1,2,'collision',length=4)
            c=r.core;ii=np.array([0,2,3])
            rr,nn,dd,span=r.multistep(ii,c.rewards[ii],c.next_states[ii],c.discounts[ii],10)
            np.testing.assert_allclose(rr[:,0],[1+.9+.81+.729,1+.9,1],rtol=1e-6)
            np.testing.assert_equal(dd,0);np.testing.assert_equal(span,[4,2,1])
            np.testing.assert_array_equal(nn,np.repeat(c.next_states[3:4],3,axis=0))
    def test_no_join_across_goal_changes_source_or_ring(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.replay(d,capacity=40);self.episode(r,1,2,'timeout',length=20)
            self.episode(r,2,2,'success',length=20)
            self.episode(r,3,4,'collision',length=20)
            c=r.core;ii=np.array([19,39,0])
            _,_,dd,span=r.multistep(ii,c.rewards[ii],c.next_states[ii],c.discounts[ii],10)
            np.testing.assert_equal(span,[1,1,10]);self.assertEqual(dd[0,0],0)
            # Same episode/source but changed goal observation is not contiguous.
            c.states[1,30]+=.1
            _,_,_,span=r.multistep(np.array([0]),c.rewards[:1],c.next_states[:1],c.discounts[:1],10)
            self.assertEqual(span[0],1)
    def test_mixture_has_terminal_anchors_unique_ids_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.replay(d)
            for ep in range(1,25):
                self.episode(r,ep,2 if ep%2 else 4,['success','collision','timeout'][ep%3])
            for ep in range(25,31):self.episode(r,ep,2,'success',source=1)
            self.assertTrue(r.size>=512)
            state=deepcopy(r.state_dict());copy=self.replay(d);copy.load_state_dict(state)
            a=r.sample_training(512);b=copy.sample_training(512)
            for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)
            self.assertEqual(r.last_sample,copy.last_sample)
            self.assertEqual(len(np.unique(r.core.last_transition_ids)),512)
            for cause in ('real_success','collision','timeout','her_success'):
                self.assertGreater(r.last_sample['terminal_counts'][cause],0)
            self.assertGreater(r.last_sample['successful_detour_reserved'],0)
            self.assertGreater(r.last_sample['n_step_mean'],1)
            with self.assertRaises(ValueError):r.add(obs(),[0,0],0,obs(),.9,scene=1)
    def test_frozen_actor_still_updates_critic_targets(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.replay(d)
            for ep in range(1,31):self.episode(r,ep,2,['success','collision','timeout'][ep%3])
            a=TD3(CFG);before=deepcopy(a.actor.state_dict());target=deepcopy(a.critic_target.state_dict())
            for _ in range(4):m=a.update(r,512,allow_actor=False)
            for k in before:torch.testing.assert_close(before[k],a.actor.state_dict()[k],rtol=0,atol=0)
            self.assertTrue(any(not torch.equal(v,a.critic_target.state_dict()[k]) for k,v in target.items()))
            self.assertIn('terminal_mae',m);self.assertIn('critic_multi_step_loss',m)
    def test_route_sampling_and_strict_collision_gate(self):
        pools=json.loads((OUT/'prepared/start_pools.json').read_text())
        c=Curriculum(CFG,pools);c.stage=5
        draws=[c.sample() for _ in range(2000)]
        selected=[x for x in draws if x['stage']==5]
        self.assertGreater(sum(x['route_class']=='detour' for x in selected)/len(selected),.8)
        self.assertGreater(len({x['route_family'] for x in selected}),2)
        for i in range(40):
            c.record({'stage':5},dict(success=i>=3,collision=i<3))
        self.assertEqual(c.stage,5);self.assertEqual(c.progress()['maximum_collisions'],2)
        self.assertEqual(c.progress()['window_size'],40)
        restored=Curriculum(CFG,pools);restored.load_state_dict(c.state_dict())
        self.assertEqual(c.sample(),restored.sample())
    def test_diagnostic_preserves_rng_weights_and_completed_failures(self):
        class Env:
            record_her=True
            fail=True
            calls=0
            def reset(self,case):
                self.calls+=1
                torch.rand(3);np.random.random();random.random()
                if self.fail and case['probe_id']=='b':raise TimeoutError('fixture')
                return obs(),{}
            def step(self,a):
                return obs(),-30.,True,dict(success=False,collision=False,timeout=True,
                    elapsed_s=30.,euclidean_distance_m=2.,discount=0.)
        with tempfile.TemporaryDirectory() as d:
            agent=TD3(CFG);before=deepcopy(agent.state_dict());env=Env()
            cases=[dict(probe_id=k,route_class='detour',route_family='fixture') for k in ('a','b')]
            rng=(torch.get_rng_state(),np.random.get_state(),random.getstate())
            with self.assertRaises(TimeoutError):probe(agent,env,Path(d),40,'test',cases)
            torch.testing.assert_close(rng[0],torch.get_rng_state(),rtol=0,atol=0)
            np.testing.assert_equal(rng[1][1],np.random.get_state()[1])
            self.assertEqual(rng[2],random.getstate())
            self.assertTrue(env.record_her and agent.actor.training)
            env.fail=False;env.calls=0
            result=probe(agent,env,Path(d),40,'test',cases)
            self.assertEqual(env.calls,1);self.assertEqual(result['timeout'],2)
            self.assertFalse(result['validation_maps_used'])
            self.assertEqual(agent.updates,before['updates'])
            for net in ('actor','critic','actor_target','critic_target'):
                for k,v in before[net].items():torch.testing.assert_close(v,agent.state_dict()[net][k],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
