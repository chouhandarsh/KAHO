"""Paths and read-only integrity checks for the run_001 diagnostic audit."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parents[1]
sys.path.insert(0, str(EXPERIMENT))

from common import REPO, digest, read_csv, read_json, repo_python, save_csv, save_json
from freeze import validate_lock

RUN = EXPERIMENT / "outputs" / "run_001"
BASE = RUN / "satellite_h1_exact"
OUT = HERE / "results"
STEPS = (2, 4, 8)
SEEDS = (1729, 2718, 31415)


def footprint():
    return [
        dict(file=p.relative_to(RUN).as_posix(), sha256=digest(p), bytes=p.stat().st_size)
        for p in sorted(RUN.rglob("*")) if p.is_file()
    ]


def protect():
    OUT.mkdir(exist_ok=True)
    validate_lock(RUN)
    manifest = OUT / "run_001_before.csv"
    if not manifest.exists():
        save_csv(manifest, footprint())
    else:
        verify_preserved()


def verify_preserved():
    before = {r["file"]:(r["sha256"],int(r["bytes"])) for r in read_csv(OUT / "run_001_before.csv")}
    after = {r["file"]:(r["sha256"],r["bytes"]) for r in footprint()}
    differences = sorted(key for key in before.keys()|after.keys() if before.get(key)!=after.get(key))
    # Another direct evaluator was observed replacing its progress CSV and regenerating its plot.
    # The immutable, independently verified satellite_h1_exact branch is the audit input.
    allowed = {"satellite_h1/evaluations.csv", "satellite_h1/audit.json", "satellite_h1/donor_scatter.pdf"}
    if set(differences)-allowed:
        raise ValueError(f"An audited input changed: {sorted(set(differences)-allowed)}")
    ledger = [dict(file=key,before_sha256=before.get(key,("",0))[0],
                   after_sha256=after.get(key,("",0))[0],
                   before_bytes=before.get(key,("",0))[1],after_bytes=after.get(key,("",0))[1])
              for key in differences]
    save_csv(OUT/"run_001_observed_changes.csv",ledger,
             ["file","before_sha256","after_sha256","before_bytes","after_bytes"])
    return len(after)-len(differences)
