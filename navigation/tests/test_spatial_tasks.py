"""Task isolation, spatial coverage, goal reset and promotion/resume contracts."""
import json,unittest,tempfile
from pathlib import Path
import torch
from copy import deepcopy
import numpy as np
from shapely.geometry import Point
from test_ep300_restore import ROOT,OUT,obs
from spatial_tasks import SpatialTasks
from curriculum import Curriculum
from environment import StaticEnv,scenes
from observation import SIZE,GOAL
from run import main_probe_due
from replay import Replay
from agent import TD3
from completion import candidate_proof
from contract import sha
CFG=json.loads((ROOT/'configs/training.json').read_text(encoding='utf-8'))

class SpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sampler=SpatialTasks(OUT/'prepared');cls.pools=json.loads((OUT/'prepared/start_pools.json').read_text())
    def test_pairs_are_main_connected_safe_and_cover_directions(self):
        rng=np.random.default_rng(931);goals=[];starts=[];bearings=[];cells=set()
        for i in range(256):
            level=i%8;case=self.sampler.sample(rng,CFG['curriculum']['geodesic_bins_m'][level],level)
            start=np.array([case['x'],case['y']]);goal=np.array(case['goal'])
            self.assertTrue(self.sampler.spawn.covers(Point(start)));self.assertTrue(self.sampler.spawn.covers(Point(goal)))
            lo,hi=CFG['curriculum']['geodesic_bins_m'][level];self.assertTrue(lo<=case['geodesic_m']<hi)
            self.assertTrue(case['spatial_task']);self.assertFalse(case['official'])
            self.assertTrue(np.isfinite(case['geodesic_m']));goals.append(goal);starts.append(start)
            bearings.append(np.arctan2(*(goal-start)[::-1]));cells.add(tuple(case['goal_cell']))
        self.assertGreater(len(cells),120)
        self.assertTrue(np.all(np.ptp(goals,axis=0)>65));self.assertTrue(np.all(np.ptp(starts,axis=0)>65))
        self.assertTrue(np.all(np.histogram(bearings,bins=np.linspace(-np.pi,np.pi,9))[0]>10))
    def test_goal_reset_restores_original_and_no_observation_change(self):
        env=StaticEnv(scenes()['main'],CFG);p=self.sampler.points[100]
        env._set_case_goal({'goal':p.tolist()});np.testing.assert_equal(env.goal,p)
        self.assertLess(env.field.query(p)[0],.01)
        env._set_case_goal({});np.testing.assert_equal(env.goal,scenes()['main']['goal'])
        self.assertIs(env.field,env.default_field);self.assertEqual(SIZE,40)
        env.scene=dict(env.scene,id='channel')
        with self.assertRaises(ValueError):env._set_case_goal({'goal':p.tolist()})
    def test_random_goal_rng_resume_and_official_rehearsal_separation(self):
        c=Curriculum(CFG,self.pools);c.stage=2
        for _ in range(5):
            case=c.sample();c.record(case,dict(success=True,collision=False))
        restored=Curriculum(CFG,self.pools);restored.load_state_dict(c.state_dict())
        for _ in range(12):self.assertEqual(c.sample(),restored.sample())
        before=deepcopy(c.history);count=c.current_cases
        for _ in range(40):c.record(dict(stage=7,sampling_kind='official_rehearsal'),dict(success=True,collision=False))
        self.assertEqual(c.history,before);self.assertEqual(c.current_cases,count)
    def test_forty_case_two_collision_gate_even_after_120_cases(self):
        c=Curriculum(CFG,self.pools);c.stage=2;c.current_cases=121
        for _ in range(3):c.record(dict(stage=2),dict(success=False,collision=True))
        for _ in range(37):self.assertFalse(c.record(dict(stage=2),dict(success=True,collision=False)))
        self.assertEqual(c.stage,2);self.assertEqual(c.progress()['required_successes'],36)
        self.assertTrue(c.record(dict(stage=2),dict(success=True,collision=False)))
        self.assertEqual(c.last_promotion['collisions'],2);self.assertEqual(c.last_promotion['cases'],40)
    def test_official_success_alone_cannot_finish_new_training(self):
        c=Curriculum(CFG,self.pools);c.stage=7
        self.assertFalse(main_probe_due(1300,c,CFG))
        c.history[7]=[dict(success=True,collision=False)]*36+[dict(success=False,collision=False)]*4
        self.assertTrue(main_probe_due(1300,c,CFG))
        c.history[7][-4:]=[dict(success=False,collision=True)]*3+[dict(success=False,collision=False)]
        self.assertFalse(main_probe_due(1300,c,CFG))

    def test_recent_real_experience_quota_is_unique_and_excludes_her(self):
        with tempfile.TemporaryDirectory() as d:
            r=Replay(d,capacity=2200,learning=CFG['replay_learning'])
            for ep in [1199,1200,1201,1202]:
                r.begin_episode(ep,route=4)
                for j in range(400):
                    s=obs();s[0]=ep/2000;s[1]=j/400
                    r.add(s,[.2,0],.1,s,.999 if j<399 else 0,0,outcome='ordinary' if j<399 else 'success')
                r.finish_episode('success',400)
            r.sample_training(512)
            self.assertEqual(r.last_sample['recent_real_reserved'],128)
            self.assertEqual(r.last_sample['duplicate_count'],0)
            ids=r.core.last_indices;valid=ids>=0;recent=(r.core.episode[ids[valid]]>1200)&(r.core.source[ids[valid]]==0)
            self.assertGreaterEqual(recent.sum(),128)
    def test_candidate_binds_spatial_and_official_to_same_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);main=root/'main';sp=root/'spatial';main.mkdir();sp.mkdir()
            a=TD3(CFG);payload=dict(agent=a.state_dict(),contract='fixture',episode=1300)
            torch.save(payload,main/'frozen_policy.pt');torch.save(payload,sp/'frozen_policy.pt')
            ss=dict(complete=True,episode=1300,cases=40,success=36,collision=2,timeout=2,
                training_updates_during_probe=0,validation_maps_used=False,checkpoint_sha256=sha(sp/'frozen_policy.pt'))
            (sp/'summary.json').write_text(json.dumps(ss))
            ms=dict(main100_passed=True,episode=1300,contract='fixture',cases=100,success=100,collisions=0,timeouts=0,route_violations=0,
                validation_maps_used=False,training_updates_during_probe=0,checkpoint=str(main/'frozen_policy.pt'),checkpoint_sha256=sha(main/'frozen_policy.pt'),spatial_probe_summary=str(sp/'summary.json'))
            proof=candidate_proof(ms,1300,'fixture');self.assertIn('spatial_checkpoint_sha256',proof)
            ss['success']=35;(sp/'summary.json').write_text(json.dumps(ss))
            with self.assertRaises(ValueError):candidate_proof(ms,1300,'fixture')
            ss['success']=36
            key=next(iter(payload['agent']['actor']));payload['agent']['actor'][key]=payload['agent']['actor'][key]+.01
            torch.save(payload,sp/'frozen_policy.pt');ss['checkpoint_sha256']=sha(sp/'frozen_policy.pt');(sp/'summary.json').write_text(json.dumps(ss))
            with self.assertRaises(ValueError):candidate_proof(ms,1300,'fixture')

if __name__=='__main__':unittest.main(verbosity=2)
