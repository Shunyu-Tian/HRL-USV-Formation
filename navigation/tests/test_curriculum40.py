"""Forty-case promotion gate from the current level, retaining earlier history."""
import json
import unittest
from copy import deepcopy
from test_ep300_restore import CFG,OUT
from curriculum import Curriculum


class FortyCaseGateTests(unittest.TestCase):
    def make(self,stage=5):
        cfg=deepcopy(CFG)
        cfg['curriculum'].update(recent_window=40,window_change_from_stage=5,previous_recent_window=20)
        c=Curriculum(cfg,json.loads((OUT/'prepared/start_pools.json').read_text()))
        c.stage=stage;return c

    def record(self,c,success,collision=False,level=5):
        return c.record({'stage':level},dict(success=success,collision=collision))

    def test_requires_full_forty_and_36_wins_with_two_collisions(self):
        c=self.make()
        for _ in range(36):self.assertFalse(self.record(c,True))
        for _ in range(2):self.assertFalse(self.record(c,False,True))
        self.assertFalse(self.record(c,False))
        self.assertTrue(self.record(c,False))
        self.assertEqual(c.stage,6);self.assertEqual(c.last_promotion['cases'],40)
        self.assertEqual(c.last_promotion['successes'],36)
        self.assertEqual(c.last_promotion['collisions'],2)
        self.assertEqual(c.progress()['window_size'],40)

    def test_three_collisions_block_promotion_even_with_37_wins(self):
        c=self.make()
        for _ in range(3):self.record(c,False,True)
        for _ in range(37):self.assertFalse(self.record(c,True))
        self.assertEqual(c.stage,5);self.assertEqual(c.progress()['collisions'],3)
        # The oldest collision ages out of the rolling window.
        self.assertTrue(self.record(c,True))
        self.assertEqual(c.last_promotion['collisions'],2)

    def test_35_wins_not_enough_and_review_results_do_not_count(self):
        c=self.make()
        for _ in range(5):self.record(c,False)
        for _ in range(35):self.assertFalse(self.record(c,True))
        before=c.state_dict()
        for _ in range(40):self.assertFalse(self.record(c,True,level=4))
        self.assertEqual(c.current_cases,40);self.assertEqual(c.recent,before['recent'])
        self.assertEqual(c.stage,5)

    def test_relaxed_success_still_has_same_collision_limit(self):
        c=self.make();c.current_cases=119
        c.history[5]=[dict(success=True,collision=False)]*31+[
            dict(success=False,collision=True)]*3+[dict(success=False,collision=False)]*5
        self.assertFalse(self.record(c,True))
        self.assertEqual(c.progress()['required_successes'],32)
        self.assertEqual(c.progress()['maximum_collisions'],2)
        c=self.make();c.current_cases=119
        c.history[5]=[dict(success=True,collision=False)]*31+[
            dict(success=False,collision=True)]*2+[dict(success=False,collision=False)]*6
        self.assertTrue(self.record(c,True))
        self.assertEqual(c.last_promotion['threshold'],.8)

    def test_previous_levels_and_checkpoint_keep_correct_windows_and_rng(self):
        c=self.make(stage=4)
        for _ in range(18):self.assertFalse(self.record(c,True,level=4))
        self.assertFalse(self.record(c,False,level=4))
        self.assertTrue(self.record(c,False,level=4))
        self.assertEqual(c.stage,5);self.assertEqual(c.last_promotion['cases'],20)
        for _ in range(45):self.record(c,False)
        self.assertEqual(len(c.recent),40);self.assertEqual(c.stage,5)
        resumed=self.make();resumed.load_state_dict(c.state_dict())
        self.assertEqual(resumed.progress(),c.progress())
        self.assertEqual(resumed.sample(),c.sample())
        self.assertEqual(resumed.window_size(6),40)
        self.assertEqual(resumed.window_size(7),40)


if __name__=='__main__':unittest.main(verbosity=2)
