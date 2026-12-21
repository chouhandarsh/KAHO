"""Run in GPU Python with the project metrics dependency installed."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


@unittest.skipUnless(importlib.util.find_spec("torch") and
                     (Path(".cache/metrics/pycocotools").exists() or importlib.util.find_spec("pycocotools")),
                     "Use the configured GPU interpreter with COCO tools")
class Metrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kaho_source import coco_metrics
        cls.measure = staticmethod(coco_metrics)
        cls.truth = [np.array([[0,.5,.5,.5,.5]]),np.empty((0,5))]
        cls.hit = np.array([[128,128,384,384,.9,0]])
        cls.empty = np.empty((0,6))

    def test_perfect(self):
        result = self.measure(self.truth,[self.hit,self.empty])
        for k in ("map50","map50_95","precision","recall"):
            self.assertAlmostEqual(result[k],1.)

    def test_empty(self):
        result = self.measure(self.truth,[self.empty,self.empty])
        self.assertTrue(all(v==0 for v in result.values()))

    def test_background_false_positive(self):
        result = self.measure(self.truth,[self.hit,self.hit])
        self.assertEqual(result["precision"],.5)
        self.assertEqual(result["recall"],1.)

    def test_low_confidence(self):
        det = self.hit.copy()
        det[0,4] = .2
        result = self.measure(self.truth,[det,self.empty])
        self.assertAlmostEqual(result["map50"],1.)
        self.assertEqual(result["recall"],0.)
