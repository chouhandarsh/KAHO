import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from kaho_similarity import check_partition, compatibility, components, describe, symmetric_kl


class Equations(unittest.TestCase):
    def test_population_variance(self):
        mu, var = describe([[1, 3, 1], [3, 3, 5]])
        np.testing.assert_array_equal(mu, [2, 3, 3])
        np.testing.assert_array_equal(var, [1, 0, 4])
        for bad in ([[1, 2]], [[1], [np.nan]], [[], []]):
            with self.assertRaises(ValueError):
                describe(bad)

    def test_direct_two_way_gaussians(self):
        # Independent full matrix expression includes both log determinants.
        def kl(a, b, floor):
            p, q = np.diag(np.maximum(a[1], floor)), np.diag(np.maximum(b[1], floor))
            diff = b[0]-a[0]
            return 0.5 * (np.trace(np.linalg.solve(q, p)) + diff @ np.linalg.solve(q, diff)
                          - len(diff) + np.linalg.slogdet(q)[1] - np.linalg.slogdet(p)[1])
        rng = np.random.default_rng(9)
        for d in (1, 4, 16, 64):
            for eps in (1e-6, 0.5):
                for _ in range(6):
                    a = (rng.normal(size=d), rng.lognormal(size=d))
                    b = (rng.normal(size=d), rng.lognormal(size=d))
                    a[1][0] = 0
                    ref = (kl(a, b, eps) + kl(b, a, eps)) / 2
                    np.testing.assert_allclose(symmetric_kl(a, b, eps), ref, rtol=1e-12)
                    self.assertEqual(symmetric_kl(a, a, eps), 0.)
                    self.assertEqual(compatibility(symmetric_kl(a, a, eps), d), 1.)
        self.assertAlmostEqual(compatibility(2., 2.), 1/np.e)
        with self.assertRaises(ValueError):
            compatibility(1., 0.)


class Leakage(unittest.TestCase):
    @staticmethod
    def row(i, role, x):
        return dict(parent_id=i, role=role, west=x, east=x+2, south=0, north=1,
                    pre_image=f"pre{i}", post_image=f"post{i}", pre_rgb_sha256=f"P{i}", post_rgb_sha256=f"Q{i}")

    def test_duplicate_guards(self):
        a, b = self.row("A", "A", 0), self.row("B", "B", 3)
        check_partition([a, b])
        for change in (dict(parent_id="A"), dict(post_image="preA"),
                       dict(post_rgb_sha256="PA"), dict(west=1)):
            with self.assertRaises(ValueError):
                check_partition([a, {**b, **change}])

    def test_connected_overlap(self):
        rows = [self.row(str(i), "A", i) for i in [0, 1, 2, 5]]
        groups, edges = components(rows)
        self.assertEqual((list(map(len, groups)), edges), ([3, 1], 2))
        check_partition(rows)
        rows[1]["role"] = "B"
        with self.assertRaises(ValueError):
            check_partition(rows)
