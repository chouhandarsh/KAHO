"""Arithmetic and camera contract tests. Synthetic inputs are never scored as evidence."""
import sys
import unittest

import numpy as np

from analyze import Bootstrap, average_ranks, score, spearman
from capture_gazebo import align_pose, camera_coordinates, decode_rgb
from common import REPO
from common import HERE, read_json
from mission_snapshot import Snapshot, active_count, field_first, finish_service, grid_cell_work, launch_capacity, retirement

sys.path.insert(0, str(REPO/"scripts"))
from kaho_similarity import symmetric_kl


class SimilarityTest(unittest.TestCase):
    def test_directional_kl_average_with_floor(self):
        epsilon = 1e-6
        a = np.array([0., .3, 1.5]), np.array([0., 2., .1])
        b = np.array([1., -.3, .2]), np.array([.01, 0., .9])
        def kl(p, q):
            m, v = p[0], np.maximum(p[1],epsilon)
            n, w = q[0], np.maximum(q[1],epsilon)
            return .5 * sum(np.log(w/v) + (v+(m-n)**2)/w - 1)
        expected = (kl(a,b)+kl(b,a))/2
        self.assertAlmostEqual(symmetric_kl(a,b,epsilon), expected, places=9)
        self.assertEqual(symmetric_kl(a,a,epsilon), 0)

    def test_tied_ranks_and_constant_groups(self):
        np.testing.assert_array_equal(average_ranks([1, 1, 2, 3]), [1.5, 1.5, 3, 4])
        self.assertIsNone(spearman([0,0,0], [1,2,3]))
        self.assertIsNone(spearman([3,2,1], [0,0,0]))
        self.assertAlmostEqual(spearman([1,1,2,3],[1,2,3,4]), .9486832980505138)
        self.assertAlmostEqual(spearman([1,2,3],[3,2,1]), -1)


class DecisionTest(unittest.TestCase):
    def test_threshold_and_own_term_hold_cutoff_fixed(self):
        shared=dict(site="site",target="target",handoff="h",receiver="adapted")
        a=dict(shared,donor="a",K_Bk=.4,DeltaAP_pp=-.5,archived_package_timestamp_ns=10,
               absolute_threshold_pass=True,diagnostic_eligible=False)
        b=dict(shared,donor="b",K_Bk=.4,DeltaAP_pp=1.,archived_package_timestamp_ns=11,
               absolute_threshold_pass=True,diagnostic_eligible=False)
        scored={r["policy"]:r for r in score([b,a])}
        self.assertEqual(scored["highest_K"]["selected"],"a")
        self.assertEqual(scored["threshold_only"]["harm"],1)
        self.assertEqual(scored["positive_DeltaK_diagnostic"]["transfer"],0)
        self.assertEqual(scored["expected_random"]["gain_pp"],.25)
        self.assertEqual(scored["oracle"]["gain_pp"],1)

    def test_event_draws_equal_weight_and_undefined_harm(self):
        boot=Bootstrap(["a","b"],2000,12017)
        self.assertEqual(boot.scalar({"a":0., "b":1.})["estimate"],.5)
        self.assertIsNone(boot.conditional({"a":0.,"b":0.},{"a":0.,"b":0.})["estimate"])


class CameraTest(unittest.TestCase):
    def test_rgb_and_row_padding(self):
        a=decode_rgb(2,1,8,"BGR_INT8",bytes([3,2,1,6,5,4,0,0]))
        np.testing.assert_array_equal(a, [[[1,2,3],[4,5,6]]])
        with self.assertRaises(ValueError):
            decode_rgb(2,1,8,"RGB_INT8",bytes(6))

    def test_alignment_range_and_tie(self):
        poses=[{"sim_ns":100},{"sim_ns":120}]
        self.assertEqual(align_pose(110,poses,[100,120],11), poses[0])
        self.assertEqual(align_pose(115,poses,[100,120],5), poses[1])
        self.assertIsNone(align_pose(1000,poses,[100,120],10))
        self.assertIsNone(align_pose(1000,[],[],10))

    def test_downward_mount_in_world_coordinates(self):
        pose=dict(qx=0.,qy=0.,qz=0.,qw=1.,x_m=5.,y_m=2.,z_m=10.)
        result=camera_coordinates(pose,[0,0,-.03],[0,np.pi/2,0])
        self.assertAlmostEqual(result["camera_z_m"],9.97)
        self.assertAlmostEqual(result["optical_z"],-1)


class SnapshotTest(unittest.TestCase):
    def test_workload_and_budget(self):
        self.assertEqual(grid_cell_work(40,2,5),4)
        self.assertEqual(launch_capacity(100,10,20,10,10,5,11,3,2),16)
        self.assertEqual(active_count(21,10),3)
        self.assertIsNone(active_count(1,0))
        self.assertEqual(finish_service(0,4,[(1,3),(4,5)]),7)

    def test_cached_upload_releases_retirement_headroom(self):
        pending=retirement(120,80,20,1000,8000,10,1,cached=False,interval_s=1,survey_w=15)
        cached=retirement(120,80,20,1000,8000,10,1,cached=True,interval_s=1,survey_w=15)
        self.assertTrue(pending["retire"])
        self.assertFalse(cached["retire"])
        self.assertEqual(cached["upload_j"],0)

    def test_local_improvements_and_distinct_completions(self):
        fixtures=read_json(HERE/"snapshot_fixtures.json")
        trap=field_first(Snapshot(fixtures["competing_field_helpers"]))
        self.assertTrue(trap["field_trial"]["locally_stable"])
        self.assertGreater(trap["field_trial"]["global_gap"],0)
        reserve=field_first(Snapshot(fixtures["shared_link_and_reserve"]))
        self.assertEqual(reserve["retained_unfinished"],[])
        self.assertTrue(reserve["joint_resolve"])
        self.assertFalse(reserve["field_trial_committed"])
        self.assertTrue(any(set(p["actions"])=={"helper_a","helper_b","reserve_1"}
                            for p in reserve["final"]["enumerated_profiles"]))
        blocked=field_first(Snapshot(fixtures["degraded_link_and_unavailable_reserve"]))
        self.assertEqual(blocked["retained_unfinished"],["E1"])


if __name__ == "__main__":
    unittest.main()
