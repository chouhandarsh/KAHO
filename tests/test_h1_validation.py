import csv,unittest,json,importlib,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
analysis=importlib.import_module("12_analysis")
out=analysis.out
read=analysis.prep.read


class Validation(unittest.TestCase):
    def test_isolation(self):
        allowed=analysis.prep.guard()
        labels=read(out/"tiles.csv")
        self.assertEqual({r["parent"] for r in labels},{r["parent_id"] for r in allowed if r["split"]=="VAL"})
        self.assertEqual(len(labels),190)
        with np.load(out/"validation_features.npz") as f:
            self.assertEqual(set(f["ids"]),{r["parent_id"] for r in allowed if r["split"] in ("ADAPT","DESC_B")})
        results=read(out/"results.csv")
        self.assertEqual(len(results),6)
        for r in results:
            self.assertEqual({r["target"],r["donor"]},analysis.prep.allowed)
            self.assertEqual(r["step"],"8")
            self.assertAlmostEqual(float(r["delta_K"]),float(r["donor_K"])-float(r["own_K"]))
            for ref in ["source","own"]:
                self.assertAlmostEqual(float(r["map50_95_vs_"+ref+"_pp"]),100*(float(r["donor_map50_95"])-float(r[ref+"_map50_95"])))

    def test_frechet_and_mmd(self):
        rng=np.random.default_rng(42)
        x,y=rng.normal(size=(2,8,4))
        def root(a):
            v,u=np.linalg.eigh(a)
            return (u*np.sqrt(np.maximum(v,0)))@u.T
        a,b=[np.cov(z.T,bias=True) for z in (x,y)]
        exact=np.sum((x.mean(0)-y.mean(0))**2)+np.trace(a+b-2*root(root(a)@b@root(a)))
        actual=analysis.distances(x,y)
        self.assertAlmostEqual(actual["frechet_squared"],exact)
        self.assertAlmostEqual(actual["mmd_squared"],analysis.distances(y,x)["mmd_squared"])
        self.assertAlmostEqual(analysis.distances(x,x)["mmd_squared"],0.)

    def test_calibration(self):
        c=json.loads((out/"calibration.json").read_text())
        r=read(out/"results.csv")
        self.assertAlmostEqual(c["zeta"],np.exp(-np.median([float(v["donor_D"]) for v in r])/896))
        for row in read(out/"temperature.csv"):
            self.assertEqual(float(row["K"])>=float(row["zeta"]),row["accept"]=="True")
