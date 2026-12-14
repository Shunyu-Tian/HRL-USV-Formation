"""Targeted rehearsal isolation and same-policy strict completion gate."""
import json,unittest,tempfile
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from test_ep300_restore import ROOT,OUT
from curriculum import Curriculum
from completion import passed_focus,candidate_proof,verified_candidate
from agent import TD3
from contract import sha
from run import main_probe_due
CFG=json.loads((ROOT/'configs/training.json').read_text())
POOLS=json.loads((OUT/'prepared/start_pools.json').read_text())
CASES=json.loads((OUT/'prepared/gate01_gate_cases.json').read_text())

def summary():
    return dict(complete=True,episode=1800,cases=21,success=21,collision=0,timeout=0,
        training_updates_during_probe=0,exploration=False,validation_maps_used=False,
        results=[dict(probe_id=c['probe_id'],success=True,collision=False,timeout=False) for c in CASES])

class FocusTests(unittest.TestCase):
    def test_registered_cases_are_main_safe_disjoint_and_same_time_limit(self):
        from spatial_tasks import SpatialTasks
        from shapely.geometry import Point
        sampler=SpatialTasks(OUT/'prepared')
        self.assertEqual(len(CASES),21);self.assertEqual(len(POOLS['gate01_focus_cases']),160)
        for c in CASES+POOLS['gate01_focus_cases']:
            self.assertTrue(sampler.spawn.covers(Point(c['x'],c['y'])))
            self.assertTrue(sampler.spawn.covers(Point(c['goal'])))
            self.assertEqual(c['stage'],4);self.assertFalse(c['official'])
            self.assertEqual(sampler.routes.classify([c['x'],c['y']],c['goal'])['route_family'],'Gate01_West')
            self.assertTrue(20<=c['geodesic_m']<32)
        original=CASES[0]
        self.assertAlmostEqual(original['geodesic_m']*2.5+20,81.89368809097752)
        for c in POOLS['gate01_focus_cases']:
            for g in CASES:
                self.assertTrue(np.hypot(c['x']-g['x'],c['y']-g['y'])>.3 or np.linalg.norm(np.array(c['goal'])-g['goal'])>.3)
    def test_sampling_mixture_and_exact_resume(self):
        c=Curriculum(CFG,POOLS);c.stage=7
        counts={'official_rehearsal':0,'route_focus':0,'general':0}
        for _ in range(100):
            case=c.sample();kind=case['sampling_kind'];counts[kind if kind in counts else 'general']+=1
            c.record(case,dict(success=True,collision=False))
        self.assertTrue(20<=counts['route_focus']<=50,counts)
        self.assertTrue(counts['official_rehearsal']>=10 and counts['general']>=25,counts)
        restored=Curriculum(CFG,POOLS);restored.load_state_dict(c.state_dict())
        for _ in range(20):self.assertEqual(c.sample(),restored.sample())
        changed=deepcopy(CFG);changed['curriculum']['route_focus']['fraction']=.4
        with self.assertRaisesRegex(ValueError,'explicit migration'):Curriculum(changed,POOLS).load_state_dict(c.state_dict())
    def test_focus_success_does_not_inflate_final_stage_window(self):
        c=Curriculum(CFG,POOLS);c.stage=7
        case=dict(POOLS['gate01_focus_cases'][0],sampling_kind='route_focus')
        for _ in range(40):self.assertFalse(c.record(case,dict(success=True,collision=False)))
        self.assertEqual(len(c.recent),0);self.assertEqual(c.current_cases,0)
        self.assertEqual(c.progress()['route_focus']['successes'],40)
        self.assertFalse(main_probe_due(1800,c,CFG))
        c.history[7]=[dict(success=True,collision=False)]*40
        self.assertTrue(main_probe_due(1820,c,CFG));self.assertFalse(main_probe_due(1821,c,CFG))
    def test_strict_gate_rejects_failure_missing_cases_and_exploration(self):
        self.assertTrue(passed_focus(summary()))
        for field,value in [('success',20),('collision',1),('timeout',1),('exploration',True),('validation_maps_used',True),('training_updates_during_probe',1)]:
            s=summary();s[field]=value;self.assertFalse(passed_focus(s),field)
        s=summary();s['results'][-1]['probe_id']=s['results'][0]['probe_id'];self.assertFalse(passed_focus(s))
        s=summary();s['results'][-1]['success']=False;self.assertFalse(passed_focus(s))
    def test_proof_binds_gate_to_same_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);main=root/'main';focus=root/'focus';main.mkdir();focus.mkdir()
            a=TD3(CFG);payload=dict(agent=a.state_dict(),contract='fixture',episode=1800)
            torch.save(payload,main/'frozen_policy.pt');torch.save(payload,focus/'frozen_policy.pt')
            s=summary();s.update(checkpoint_sha256=sha(focus/'frozen_policy.pt'),case_file_sha256='cases-fixture')
            sp=focus/'summary.json';sp.write_text(json.dumps(s))
            ms=dict(main100_passed=True,episode=1800,contract='fixture',cases=100,success=100,collisions=0,timeouts=0,route_violations=0,
                validation_maps_used=False,training_updates_during_probe=0,checkpoint=str(main/'frozen_policy.pt'),checkpoint_sha256=sha(main/'frozen_policy.pt'),focus_probe_summary=str(sp))
            self.assertIn('focus_probe_summary',candidate_proof(ms,1800,'fixture'))
            s['success']=20;sp.write_text(json.dumps(s))
            with self.assertRaisesRegex(ValueError,'Gate01 focus gate'):candidate_proof(ms,1800,'fixture')
            s['success']=21;key=next(iter(payload['agent']['actor']));payload['agent']['actor'][key]=payload['agent']['actor'][key]+.01
            torch.save(payload,focus/'frozen_policy.pt');s['checkpoint_sha256']=sha(focus/'frozen_policy.pt');sp.write_text(json.dumps(s))
            with self.assertRaisesRegex(ValueError,'different weights'):candidate_proof(ms,1800,'fixture')
            with self.assertRaisesRegex(ValueError,'strict route gate'):
                verified_candidate(dict(training_completion={'reason':'main_100_passed'},curriculum={'focus_options':{'enabled':True}}),root/'training')

if __name__=='__main__':unittest.main(verbosity=2)
