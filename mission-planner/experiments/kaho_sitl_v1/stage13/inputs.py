"""Shared paths and locked inputs for the formal Stage 13 evaluation."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
from common import REPO, digest, read_csv, read_json, repo_python, save_csv, save_json

WORKSPACE = HERE.parents[2]
OUT = WORKSPACE / "results" / "h1_test"
ARCHIVE = REPO / "results" / "h1_test"
LOCK = REPO / "results" / "h1_validation"
CONF = read_json(REPO / "configs" / "13_test.yaml")
TARGETS = CONF["targets"]
DONORS = sorted(TARGETS + ["midwest-flooding", "santa-rosa-wildfire"])
SEEDS = CONF["seeds"]
ARMS = [("source", 0)] + [(d, s) for d in DONORS for s in SEEDS]
EPSILON = 1e-6
TAU = 896
CUTOFF = 0.09604061945329001
TITLES = dict(zip(
    TARGETS + ["midwest-flooding", "santa-rosa-wildfire"],
    ["Harvey North", "Harvey South", "Matthew", "Michael", "Mexico", "Palu", "Midwest", "Santa Rosa"],
))


def name(target, donor, order):
    return f"{target}__{donor}_{order}.npz"


def metadata():
    if digest(LOCK / "protocol_lock.json") != CONF["lock_sha256"]:
        raise ValueError("Stage 12 lock digest mismatch")
    hashes = read_json(LOCK / "protocol_lock.json")
    for relative, expected in hashes.items():
        if digest(REPO / relative) != expected:
            raise ValueError(f"Frozen input changed: {relative}")
    parents = read_csv(REPO / "results" / "h1" / "locked_parents.csv")
    if len(parents) != 455 or len({r["parent_id"] for r in parents}) != len(parents):
        raise ValueError("Duplicate or missing locked parent")
    if sorted({r["domain"] for r in parents if r["target"] == "test"}) != TARGETS:
        raise ValueError("Locked target mismatch")
    tiles = read_csv(ARCHIVE / "tiles.csv")
    return hashes, parents, tiles
