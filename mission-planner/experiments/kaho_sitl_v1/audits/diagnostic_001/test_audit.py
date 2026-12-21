import unittest

import numpy as np

from audit_stats import counterfactual
from verify_geometry import components, describe


class GeometryTest(unittest.TestCase):
    def test_formula_and_variance_floor(self):
        a=(np.array([0.,1.]),np.array([0.,3.]))
        b=(np.array([1.,2.]),np.array([1.,2.]))
        ab=components(a,b,1e-6)
        ba=components(b,a,1e-6)
        self.assertAlmostEqual(ab[0],ba[0],places=9)
        self.assertEqual((ab[3],ab[4]),(1,0))
        self.assertAlmostEqual(ab[0],ab[1].sum()+ab[2].sum(),places=9)

    def test_population_variance(self):
        mean,var=describe([[0.,3.],[2.,7.]])
        np.testing.assert_array_equal(mean,[1,5])
        np.testing.assert_array_equal(var,[1,4])


class PolicyTest(unittest.TestCase):
    def fixture(self):
        common=dict(site="event",target="grid",handoff="decision",receiver="adapted",
                    K_own=.2,cutoff=.1)
        return [
            dict(common,donor="a",K_Bk=.3,DeltaK=.1,DeltaAP_pp=.5,archived_package_timestamp_ns=1),
            dict(common,donor="b",K_Bk=.08,DeltaK=-.12,DeltaAP_pp=-.4,archived_package_timestamp_ns=2),
        ]

    def test_matched_gate_and_harm(self):
        result={r["policy"]:r for r in counterfactual(self.fixture(),.25)}
        self.assertEqual(result["positive_delta_k"]["transfer"],result["random_match_gate"]["transfer"])
        self.assertEqual(result["positive_delta_k"]["harm_per_decision"],0.)
        self.assertEqual(result["random_match_gate"]["harm_per_decision"],.5)
        self.assertEqual(result["random_match_rate"]["harm_per_decision"],.125)
        self.assertEqual(result["lowest_compatibility"]["choice_set"],"b")
        self.assertEqual(result["offline_oracle"]["choice_set"],"a")

    def test_same_gate_preserves_abstention(self):
        items=self.fixture()
        items[0]["DeltaK"]=-.1
        result={r["policy"]:r for r in counterfactual(items,.25)}
        self.assertEqual(result["positive_delta_k"]["transfer"],0.)
        self.assertEqual(result["random_match_gate"]["transfer"],0.)
        self.assertEqual(result["random_match_rate"]["transfer"],.25)


if __name__=="__main__":
    unittest.main()
