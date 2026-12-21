import csv
from pathlib import Path
import unittest
import numpy as np

out=Path("results/replacement")


def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))


class Replacement(unittest.TestCase):
    def test_start_and_orders(self):
        order=read("order.csv")
        parents=list(dict.fromkeys(r["parent_id"] for r in order))
        self.assertEqual((len(parents),len(order)),(12,46))
        logs=read("updates.csv")
        self.assertEqual(len(logs),108)
        for seed in ("1729","2718","31415"):
            for arm in ("kaho","conventional","uninterrupted"):
                steps=[r for r in logs if r["seed"]==seed and r["arm"]==arm]
                self.assertEqual([r["parent"] for r in steps],parents)
                self.assertEqual(float(steps[0]["ema_before"])>0,arm=="uninterrupted")
            with np.load(out/f"{seed}_kaho.npz") as k,np.load(out/f"{seed}_uninterrupted.npz") as u:
                for i,r in enumerate(order):
                    if r["parent_id"]==parents[0]:
                        np.testing.assert_array_equal(k[f"arr_{i}"],u[f"arr_{i}"],strict=True)
            with np.load(out/f"{seed}_conventional.npz") as a,np.load(out/"1729_conventional.npz") as b:
                for i in range(46):
                    np.testing.assert_array_equal(a[f"arr_{i}"],b[f"arr_{i}"],strict=True)

    def test_pooled_counts(self):
        single=read("parents.csv")
        curves=read("cumulative.csv")
        self.assertEqual((len(single),len(curves)),(108,108))
        for r in curves:
            rows=[p for p in single if p["arm"]==r["arm"] and p["seed"]==r["seed"] and int(p["end"])<=int(r["end"])]
            for k in ("boxes","tp","detections","tiles"):
                self.assertEqual(int(r[k]),sum(int(p[k]) for p in rows))
            if r["end"] in ("1","12"):
                endpoint=next(p for p in read("results.csv") if p["seed"]==r["seed"] and p["arm"]==r["arm"] and p["end"]==r["end"] and p["start"]=="1")
                for k in ("map50","map50_95","precision","recall"):
                    self.assertEqual(r[k],endpoint[k])
