import unittest,csv,hashlib,json
from pathlib import Path
import numpy as np
out=Path("results/h1")


def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))


class Donors(unittest.TestCase):
    def test_provenance(self):
        rows=read("locked_parents.csv")
        steps=read("updates.csv")
        pkgs=read("checkpoints.csv")
        self.assertEqual((len(steps),len(pkgs)),(192,72))
        for p in pkgs:
            valid={r["parent_id"] for r in rows if r["domain"]==p["domain"] and r["split"]=="ADAPT"}
            log=[r for r in steps if r["domain"]==p["domain"] and r["seed"]==p["seed"]]
            self.assertEqual({r["parent"] for r in log},valid)
            self.assertEqual([r["parent"] for r in log[:int(p["step"])] if r["updated"]=="True"],p["contributors"].split("|"))
            self.assertEqual(hashlib.sha256(Path(p["payload"]).read_bytes()).hexdigest(),p["sha256"])
            self.assertGreater(int(p["changed"]),0)

    def test_matrices(self):
        def matrix(key):
            data=read(key+".csv")
            return np.array([list(x.values())[1:] for x in data],float)
        k,d=matrix("K_mean"),matrix("D_mean")
        self.assertEqual(k.shape,(8,8))
        np.testing.assert_allclose(k,np.exp(-d/896),rtol=1e-12)
        sym=matrix("descriptor_only_D")
        np.testing.assert_allclose(sym,sym.T)
        np.testing.assert_array_equal(sym.diagonal(),0)
        self.assertTrue((d.diagonal()>0).all())
        for seed in [1729,2718,31415]:
            np.testing.assert_allclose(matrix(f"K_{seed}"),k,rtol=1e-12)

    def test_disjoint_descriptors(self):
        rows=read("locked_parents.csv")
        with np.load(out/"h0.npz") as z,np.load(out/"target_descriptors.npz") as targets:
            features=dict(zip(z["ids"].tolist(),z["features"]))
            self.assertEqual(len(features),128)
            for i,d in enumerate(targets["domains"]):
                ids=[r["parent_id"] for r in rows if r["domain"]==d and r["split"]=="DESC_B"]
                self.assertEqual(len(ids),8)
                x=np.array([features[p] for p in ids],float)
                np.testing.assert_array_equal(x.mean(0),targets["means"][i])
                np.testing.assert_array_equal(x.var(0),targets["variances"][i])
