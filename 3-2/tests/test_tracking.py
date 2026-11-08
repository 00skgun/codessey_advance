import itertools
import unittest

import numpy as np

from evaluation import associate, count_runs, score_event
from tracker import Tracker, assign, hungarian, iou


class AssignmentTests(unittest.TestCase):
    def test_hungarian_matches_exhaustive_optimum(self):
        rng = np.random.default_rng(32)
        for n, m in [(1,4),(2,3),(3,3),(4,2),(4,4)]:
            for _ in range(12):
                cost = rng.integers(-5,20,(n,m))
                pairs = hungarian(cost)
                if n <= m:
                    optimum = min(sum(cost[i,j] for i,j in enumerate(cols)) for cols in itertools.permutations(range(m),n))
                else:
                    optimum = min(sum(cost[i,j] for j,i in enumerate(rows)) for rows in itertools.permutations(range(n),m))
                self.assertEqual(sum(cost[i,j] for i,j in pairs),optimum)

    def test_hungarian_can_beat_greedy(self):
        cost=np.array([[1.,2.],[2.,100.]])
        valid=np.ones_like(cost,dtype=bool)
        self.assertEqual(sum(cost[i,j] for i,j in assign(cost,valid,"greedy")),101)
        self.assertEqual(sum(cost[i,j] for i,j in assign(cost,valid,"hungarian")),4)

    def test_gated_assignment_prioritizes_cardinality(self):
        cost=np.array([[1.,2.],[2.,100.]])
        self.assertEqual(set(assign(cost,cost<10,"hungarian")),{(0,1),(1,0)})

    def test_all_invalid_and_empty(self):
        for method in ["greedy","hungarian"]:
            self.assertEqual(assign(np.ones((2,2)),np.zeros((2,2),bool),method),[])
            self.assertEqual(assign(np.zeros((0,2)),np.zeros((0,2),bool),method),[])

    def test_hungarian_rejects_nonfinite(self):
        with self.assertRaises(ValueError):
            hungarian([[float("nan")]])


class TrackerTests(unittest.TestCase):
    def test_identity_and_path(self):
        t=Tracker()
        self.assertEqual(t.update([(0,0,20,20)])[0].id,1)
        track=t.update([(5,0,20,20)])[0]
        self.assertEqual(track.id,1)
        self.assertEqual(len(track.history),2)

    def test_reordered_detections_and_unique_assignment(self):
        t=Tracker(max_distance=30)
        t.update([(0,0,10,10),(100,0,10,10)])
        tracks=t.update([(101,0,10,10),(1,0,10,10)])
        self.assertEqual({s.id:s.box[0] for s in tracks},{1:1,2:101})

    def test_unobserved_track_is_not_reported(self):
        t=Tracker(max_missed=2)
        t.update([(0,0,10,10)])
        self.assertEqual(t.update([]),[])
        self.assertIn(1,t.tracks)
        self.assertEqual(t.update([(2,0,10,10)])[0].id,1)

    def test_expiry_does_not_reuse_id(self):
        t=Tracker(max_missed=1)
        t.update([(0,0,10,10)])
        t.update([])
        t.update([])
        self.assertNotIn(1,t.tracks)
        self.assertEqual(t.update([(0,0,10,10)])[0].id,2)

    def test_distance_gate(self):
        t=Tracker(max_distance=5)
        t.update([(0,0,10,10)])
        self.assertEqual(t.update([(20,0,10,10)])[0].id,2)

    def test_iou_and_iou_tracking(self):
        self.assertAlmostEqual(iou((0,0,10,10),(5,0,10,10)),1/3)
        self.assertEqual(iou((0,0,10,10),(30,0,10,10)),0)
        t=Tracker(metric="iou")
        t.update([(0,0,10,10)])
        self.assertEqual(t.update([(2,0,10,10)])[0].id,1)

    def test_kalman_after_short_gap(self):
        t=Tracker(kalman=True,max_distance=12)
        for x in range(0,40,5):
            self.assertEqual(t.update([(x,0,10,10)])[0].id,1)
        t.update([])
        t.update([])
        self.assertEqual(t.update([(50,0,10,10)])[0].id,1)


class MetricTests(unittest.TestCase):
    def rows(self, ids, excluded=()):
        return [{"frame":i,"object_id":1,"track_id":identity,"excluded":i in excluded} for i,identity in enumerate(ids)]

    def test_five_frame_switch_threshold(self):
        self.assertEqual(score_event(self.rows([1]*5+[2]*4))["id_switches"],0)
        self.assertEqual(score_event(self.rows([1]*5+[2]*5))["id_switches"],1)
        self.assertEqual(score_event(self.rows([1]*5+[2]*20))["id_switches"],1)

    def test_ten_frame_failure_threshold(self):
        self.assertEqual(score_event(self.rows([1]*5+[None]*9))["tracking_failures"],0)
        self.assertEqual(score_event(self.rows([1]*5+[None]*10))["tracking_failures"],1)
        self.assertEqual(score_event(self.rows([None]*30))["tracking_failures"],1)

    def test_occlusion_excluded_and_breaks_run(self):
        result=score_event(self.rows([1]*5+[None]*20,range(10,15)))
        self.assertEqual(result["tracking_failures"],1) # final ten eligible misses
        self.assertEqual(result["excluded_object_frames"],5)
        result=score_event(self.rows([1]*5+[None]*10,range(5,15)))
        self.assertEqual(result["tracking_failures"],0)
        self.assertEqual(result["retention_rate"],1)

    def test_switch_requires_consecutive_observations(self):
        self.assertEqual(score_event(self.rows([1]*5+[2]*3+[None]+[2]*3))["id_switches"],0)

    def test_missing_frame_numbers_break_runs(self):
        rows=self.rows([1]*5+[2]*5)
        rows[-1]["frame"]+=1
        self.assertEqual(score_event(rows)["id_switches"],0)

    def test_ground_truth_association_is_one_to_one(self):
        t=Tracker()
        tracks=t.update([(0,0,20,20)])
        truth=[{"object_id":i,"box":(0,0,20,20)} for i in [1,2]]
        self.assertEqual(len(associate(truth,tracks)),1)

    def test_run_counts(self):
        self.assertEqual(count_runs([True]*10+[False]+[True]*5,5),2)


if __name__=="__main__":
    unittest.main()
