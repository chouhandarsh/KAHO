import argparse
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path

from common import DEFAULT_RUN, HERE, REPO, digest, read_json, save_json


INPUTS = (
    "configs/13_test.yaml", "configs/03_similarity.yaml", "configs/04_transfer.yaml",
    "checkpoints/source_building.pt", "checkpoints/tta/source_stats.pt",
    "results/h1_audit/pixels.csv", "results/h1_audit/proposed_counts.csv",
    "results/transfer/splits/parents.csv", "results/transfer/splits/tiles.csv",
    "results/h1/updates.csv", "results/h1/verification.json",
    "results/h1_test/tiles.csv", "results/h1_test/inference.csv", "results/h1_test/inference.json",
    "results/h1_validation/protocol_lock.json", "results/h1_validation/tiles.csv",
    "scripts/03_similarity.py", "scripts/04_transfer_splits.py", "scripts/13_predict.py",
)


def validate_lock(run):
    lock = read_json(run / "lock.json")
    for rel, value in lock["file_hashes"].items():
        if digest(REPO / rel) != value:
            raise ValueError(f"Locked input changed: {rel}")
    if digest(run / "PROTOCOL.md") != lock["protocol_sha256"]:
        raise ValueError("Archived protocol changed")
    return lock


def freeze(run):
    run.mkdir(parents=True, exist_ok=True)
    if (run / "lock.json").exists():
        validate_lock(run)
        return
    inherited = REPO / "results/h1_validation/protocol_lock.json"
    if digest(inherited) != read_json(REPO / "configs/13_test.yaml")["lock_sha256"]:
        raise ValueError("Inherited protocol lock changed")
    pins = read_json(inherited)
    for rel, value in pins.items():
        if digest(REPO / rel) != value:
            raise ValueError(f"Inherited input changed: {rel}")
    for rel in INPUTS:
        pins[rel] = digest(REPO / rel)
    if pins["checkpoints/source_building.pt"] != read_json(REPO / "configs/06_tta.yaml")["source_sha256"]:
        raise ValueError("Unexpected source checkpoint")
    shutil.copyfile(HERE / "PROTOCOL.md", run / "PROTOCOL.md")
    shutil.copyfile(REPO / "results/h1/locked_parents.csv", run / "locked_satellite_parents.csv")
    shutil.copyfile(REPO / "results/h1_test/tiles.csv", run / "satellite_frame_index.csv")
    save_json(run / "lock.json", {
        "frozen_utc": datetime.now(timezone.utc).isoformat(), "os": platform.platform(),
        "revision": None, "revision_note": "No .git found in the supplied KAHO directory",
        "protocol_sha256": digest(run / "PROTOCOL.md"), "file_hashes": pins,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    options = parser.parse_args()
    freeze(options.run.resolve())
    print(options.run.resolve() / "lock.json", flush=True)
