"""Replay retained evidence in scratch space without training or rewriting archives."""
import argparse
from importlib import import_module
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "experiments" / "kaho_sitl_v1"))
from common import REPO, digest, read_csv, read_json, repo_python, save_json


def compare(current, historical):
    if isinstance(current, dict):
        assert current.keys() == historical.keys()
        for key in current:
            compare(current[key], historical[key])
    elif isinstance(current, list):
        assert len(current) == len(historical)
        for a, b in zip(current, historical, strict=True):
            compare(a, b)
    elif isinstance(current, (int, float)):
        np.testing.assert_allclose(current, historical, atol=1e-12, rtol=0)
    else:
        assert current == historical


def similarity(scratch):
    legacy = import_module("03_similarity")
    from similarity_report import analyze

    original = REPO / "results" / "similarity"
    rows = [r for r in read_csv(original / "manifest.csv") if r["role"] in legacy.ROLES]
    assert len(rows) == 332
    legacy.OUT = scratch
    shutil.copyfile(original / "features.npz", scratch / "features.npz")
    x = legacy.cached_features(rows, verify_cache=True)
    analyze(rows, x, legacy.CFG, scratch)
    for file in ("similarity.csv", "within_florence_control.csv"):
        observed, saved = read_csv(scratch / file), read_csv(original / file)
        assert len(observed) == len(saved)
        for a, b in zip(observed, saved, strict=True):
            for key in ("D_sym", "K"):
                compare(float(a[key]), float(b[key]))
            assert a["comparison"] == b["comparison"] and a["sampling_seed"] == b["sampling_seed"]
    compare(read_json(scratch / "summary.json"), read_json(original / "summary.json"))
    with np.load(scratch / "resamples.npz") as current, np.load(original / "resamples.npz") as saved:
        for key in saved.files:
            np.testing.assert_allclose(current[key], saved[key], atol=1e-12, rtol=0)
    return dict(exact_fresh_gpu_embeddings=len(x), matched_32_image_scores=9, paired_bootstrap_draws=2000)


def adaptation(scratch):
    legacy = import_module("06_diagnose")
    original = REPO / "results" / "continual_tta"
    files = ["adapt_h0.npz", "summary.json"] + [f"steps_{s}.csv" for s in legacy.cfg["seeds"]]
    for file in files:
        shutil.copyfile(original / file, scratch / file)
    legacy.out = scratch
    legacy.main()
    compare(read_json(scratch / "diagnostics.json"), read_json(original / "diagnostics.json"))
    current, archived = read_csv(scratch / "replay.csv"), read_csv(original / "replay.csv")
    assert len(current) == len(archived) == 72
    for a, b in zip(current, archived, strict=True):
        assert (a["seed"], a["step"]) == (b["seed"], b["step"])
        for key in ("adapted", "frozen"):
            compare(float(a[key]), float(b[key]))
    return dict(alignment_steps=72, descriptor_and_contributor_checks=9)


def detector(scratch):
    legacy = import_module("05_source")
    original = REPO / "results" / "source_training"
    shutil.copyfile(original / "best_predictions.npz", scratch / "best_predictions.npz")
    legacy.out = scratch
    legacy.verify()
    fresh, saved = read_json(scratch / "verified.json"), read_json(original / "verified.json")
    for key in ("epoch", "sha256", "building", "identical_prediction_arrays", "frozen_backbone_verified"):
        compare(fresh[key], saved[key])
    return dict(epoch=fresh["epoch"], exact_validation_predictions=fresh["identical_prediction_arrays"],
                checkpoint_sha256=fresh["sha256"])


def predictions(base, manifest, filename):
    with np.load(base / f"{filename}.npz") as saved:
        assert len(saved.files) == len(manifest)
        return [saved[f"arr_{i}"] for i in range(len(manifest))]


def handoff():
    from kaho_similarity import check_partition
    from kaho_source import coco_metrics, cfg, weights
    from kaho_tta import decode_payload

    roots = REPO / "results"
    source = read_json(roots / "source_training" / "verified.json")
    assert source["sha256"] == digest(weights)
    splits = roots / "transfer" / "splits"
    parents = read_csv(splits / "parents.csv")
    for p in parents:
        for coord in ("west", "south", "east", "north"):
            p[coord] = float(p[coord])
    check_partition(parents)
    assert digest(splits / "tiles.csv") == cfg["tiles_sha256"]
    tiles = read_csv(splits / "tiles.csv")
    packages = read_csv(roots / "continual_tta" / "checkpoints.csv")
    assert len(packages) == 9
    for r in packages:
        path = REPO / "checkpoints" / "tta" / f"adapter_{r['seed']}_{r['step']}.kaho"
        assert digest(path) == r["sha256"]
        p = decode_payload(path.read_bytes())
        assert len(p["adapters"]) == 12 and (str(p["seed"]), str(p["step"])) == (r["seed"], r["step"])
    counts, matches = {}, 0
    for role, folder in (("SOURCE_VAL", "source_training"), ("TEST", "knowledge_transfer"), ("STREAM", "replacement")):
        base = roots / folder
        manifest = [r for r in tiles if r["role"] == role]
        labels = []
        for r in manifest:
            path = REPO / r["label"]
            assert digest(path) == r["label_sha256"]
            labels.append(np.array(path.read_bytes().split(), dtype=np.float32).reshape(-1, 5))
        if role == "SOURCE_VAL":
            compare(coco_metrics(labels, predictions(base, manifest, "best_predictions")), source["building"])
            counts[role] = 1
            continue
        assert manifest == read_csv(base / ("test_order.csv" if role == "TEST" else "order.csv"))
        records = read_csv(base / "results.csv")
        parents_in_order = list(dict.fromkeys(r["parent_id"] for r in manifest))
        parent_number = {p: i for i, p in enumerate(parents_in_order, 1)}
        for row in records:
            arm = row.get("model", row.get("arm"))
            pred = predictions(base, manifest, f"{row['seed']}_{arm}")
            if role == "STREAM":
                indices = [i for i, r in enumerate(manifest)
                           if int(row["start"]) <= parent_number[r["parent_id"]] <= int(row["end"])]
                metrics = coco_metrics([labels[i] for i in indices], [pred[i] for i in indices])
            else:
                metrics = coco_metrics(labels, pred)
                if arm in {"A", "B"}:
                    receiver = "C_before" if arm == "A" else "C_after"
                    other = predictions(base, manifest, f"{row['seed']}_{receiver}")
                    for a, b in zip(pred, other, strict=True):
                        np.testing.assert_array_equal(a, b, strict=True)
                        if arm == "B":
                            matches += len(a)
            compare(metrics, {k: float(row[k]) for k in metrics})
        counts[role] = len(records)
        print(role, counts[role], "score rows reproduced", flush=True)
    assert counts == dict(SOURCE_VAL=1, TEST=12, STREAM=54) and matches == 7813
    cost = roots / "knowledge_transfer"
    summary = read_json(cost / "summary.json")
    timing = read_csv(cost / "timing.csv")
    assert len(timing) == 30
    for key, value in summary["median_ms"].items():
        compare(float(np.median([float(r[key]) for r in timing])), value)
    sizes = summary["sizes"]
    assert {int(r["bytes"]) for r in packages} == {sizes["payload_bytes"]}
    for row in read_csv(cost / "estimated_network.csv"):
        mbps = float(row["mbps"])
        for key, size in (("payload_ms", sizes["payload_bytes"]), ("full_ms", sizes["full_bytes"])):
            compare(size * 8 / (1000 * mbps), float(row[key]))
    return dict(rows_rescored=counts, matched_donor_detections=matches,
                verified_payloads=len(packages), timing_trials=len(timing), sizes_bytes=sizes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("similarity", "detector", "adaptation", "handoff"))
    phase = parser.parse_args().phase
    out = WORKSPACE / "results" / "report" / "checks"
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_OFFLINE", "true")
    repo_python(out)
    if phase == "handoff":
        evidence = handoff()
    else:
        with TemporaryDirectory(prefix="kaho_verify_") as temp:
            evidence = {"similarity": similarity, "detector": detector, "adaptation": adaptation}[phase](Path(temp))
    save_json(out / f"{phase}.json", evidence)
    print(phase, evidence, flush=True)


if __name__ == "__main__":
    main()
