from pathlib import Path
import csv,unittest,sys,importlib
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def read(name):
    with open(name) as f:
        return list(csv.DictReader(f))


class Audit(unittest.TestCase):
    def test_isolation(self):
        proposed=read("results/h1_audit/proposed_parents.csv")
        prior={r["parent_id"] for r in read("results/transfer/splits/parents.csv")}
        self.assertFalse(prior.intersection(r["parent_id"] for r in proposed))
        self.assertEqual(len(set(r["parent_id"] for r in proposed)),len(proposed))
        roles,events,domains=defaultdict(set),defaultdict(set),defaultdict(set)
        for r in proposed:
            roles[r["group"]].add((r["domain"],r["split"]))
            events[r["event"]].add(r["target"])
            domains[r["domain"]].add(r["split"])
        self.assertTrue(all(len(s)==1 for s in list(roles.values())+list(events.values())))
        self.assertEqual(len(domains),8)
        self.assertTrue(all(s=={"ADAPT","DESC_B","VAL","TEST"} for s in domains.values()))

    def test_pixel_collisions(self):
        import importlib.util
        if not importlib.util.find_spec("shapely"):
            self.skipTest("Use Stage 4 CPU Python")
        audit=importlib.import_module("10_eligibility")
        def row(n):
            return dict(parent_id=str(n),role=str(n),west=n,east=n+1,south=0,north=1,
                        pre_image="pre"+str(n),post_image="post"+str(n),pre_rgb_sha256="x"+str(n),
                        post_rgb_sha256="y"+str(n),pixels=["blank","hash"+str(n)])
        a,b=row(1),row(2)
        audit.verify([a,b])
        b["pixels"]=a["pixels"]
        with self.assertRaisesRegex(ValueError,"quadrant"):
            audit.verify([a,b])

