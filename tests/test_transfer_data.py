"""Verify the generated handoff data independently of training code."""
import csv
import hashlib
import sys
import unittest
from pathlib import Path
from collections import Counter

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from kaho_similarity import check_partition

OUT = Path("results/transfer/splits")


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


class TransferData(unittest.TestCase):
    def test_parents(self):
        rows = read("parents.csv")
        for r in rows:
            for k in ("west","east","south","north"):
                r[k] = float(r[k])
            self.assertEqual(r["prior"] == "DESC_B", r["role"] == "DESC_B")
            self.assertEqual(r["event"] == "socal-fire", r["role"] in ("TRAIN","SOURCE_VAL"))
        check_partition(rows)
        self.assertEqual(Counter(r["role"] for r in rows),
                         dict(TRAIN=261, SOURCE_VAL=46, ADAPT=24, DESC_B=32, VAL=10, STREAM=12, TEST=24))

    def test_tiles(self):
        roles = {r["parent_id"]:r["role"] for r in read("parents.csv")}
        remaining = {(p,str(i)) for p in roles for i in range(4)}
        hashes = {}
        files = set()
        for row in read("excluded.csv"):
            remaining.remove((row["parent_id"],row["quadrant"]))
            self.assertEqual(row["rgb_sha256"],hashlib.sha256(bytes(512*512*3)).hexdigest())
        for row in read("tiles.csv"):
            parent, role = row["parent_id"],row["role"]
            self.assertEqual(roles[parent],role)
            remaining.remove((parent,row["quadrant"]))
            path = Path(row["image"])
            self.assertEqual(path.parent.name,role)
            files.add(path)
            with Image.open(path) as im:
                self.assertEqual((im.mode,im.size),("RGB",(512,512)))
                sha = hashlib.sha256(im.tobytes()).hexdigest()
            self.assertEqual(sha,row["rgb_sha256"])
            self.assertEqual(hashes.setdefault(sha,role),role)
            label = Path("data/transfer/labels")/role/(path.stem+".txt")
            if role in ("ADAPT","DESC_B"):
                self.assertFalse(label.exists() or row["label"])
                continue
            self.assertEqual(label,Path(row["label"]))
            self.assertEqual(hashlib.sha256(label.read_bytes()).hexdigest(),row["label_sha256"])
            for line in label.read_text().splitlines():
                cls,x,y,w,h = map(float,line.split())
                self.assertEqual(cls,0)
                for center,side in ((x,w),(y,h)):
                    self.assertTrue(side > 0 and center-side/2 >= -1e-9 and center+side/2 <= 1+1e-9)
        self.assertFalse(remaining)
        self.assertEqual(files,set(Path("data/transfer/images").rglob("*.png")))
