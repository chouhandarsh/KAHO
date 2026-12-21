"""Independent integrity checks against the saved Stage 7 artifacts."""
import unittest
from pathlib import Path
import numpy as np
import json,csv

OUT=Path("results/knowledge_transfer")


class Handoff(unittest.TestCase):
    def test_independent_predictions(self):
        for seed in (1729,2718,31415):
            def load(model):
                with np.load(OUT/f"{seed}_{model}.npz") as f:
                    return [f[f"arr_{i}"] for i in range(94)]
            a,b=load("A"),load("B")
            self.assertTrue(any(not np.array_equal(x,y) for x,y in zip(a,b)))
            for ref,other in ((a,load("C_before")),(b,load("C_after"))):
                for x,y in zip(ref,other):
                    np.testing.assert_array_equal(x,y,strict=True)
                    self.assertTrue(np.isfinite(y).all())

    def test_state(self):
        for seed in (1729,2718,31415):
            d=json.loads((OUT/f"checks_{seed}.json").read_text())
            self.assertTrue(all(d[k] for k in ("independent_storage","replay_exact","evaluation_unchanged")))
            self.assertTrue(all(d["cache_equal"].values()))
            self.assertEqual((d["base_keys"],d["adapter_keys"],d["buffers"]),(355,12,171))
            self.assertFalse(d["missing"] or d["unexpected"])

    def test_measurements(self):
        with (OUT/"timing.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),30)
        for r in rows:
            package=Path("checkpoints/tta")/f"adapter_{r['seed']}_24.kaho"
            self.assertEqual(int(r["payload_bytes"]),package.stat().st_size)
            self.assertAlmostEqual(float(r["package_total_ms"]),sum(float(r[k]) for k in ("serialize_ms","deserialize_ms","restore_ms")))
