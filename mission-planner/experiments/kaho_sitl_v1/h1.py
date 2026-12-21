"""Score the locked, previously inferred xBD replay and analyze donor decisions."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from common import DEFAULT_RUN, REPO, digest, read_csv, read_json, repo_python, save_csv, save_json
from freeze import validate_lock


STATES = ("fresh", "adapted")
SMOKE_TARGET = "hurricane-harvey-south"
SMOKE_SEED = 1729
SMOKE_DONORS = ("hurricane-michael", "midwest-flooding", "palu-tsunami")


def grouped(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result


def descriptors_and_payloads(folder, parents, eps, tau):
    import torch
    from kaho_similarity import describe, symmetric_kl, compatibility
    from kaho_tta import decode_payload, identity

    source_stats = torch.load("checkpoints/tta/source_stats.pt", weights_only=True, map_location="cpu")
    train = [r for r in read_csv("results/transfer/splits/parents.csv") if r["role"] == "TRAIN"]
    train_ids = {r["parent_id"] for r in train}
    source_ids = source_stats["source_ids"]
    source_vectors = source_stats["descriptor"].numpy()
    if (source_stats["identity"] != identity or source_vectors.shape != (len(source_ids), 896)
            or len(set(source_ids)) != len(source_ids) or not set(source_ids) <= train_ids
            or set(source_ids) & {r["parent_id"] for r in parents}):
        raise ValueError("Invalid fresh source descriptor")
    source = describe(source_vectors)
    role = grouped(parents, "domain", "split")
    with np.load("results/h1/h0.npz", allow_pickle=False) as stored:
        vectors = dict(zip(stored["ids"].tolist(), stored["features"]))
    expected = {r["parent_id"] for r in parents if r["split"] in {"ADAPT", "DESC_B"}}
    if set(vectors) != expected or len(vectors) != 128 or any(x.shape != (896,) for x in vectors.values()):
        raise ValueError("Unexpected frozen descriptor library")
    target = {
        domain: describe([vectors[r["parent_id"]] for r in rows])
        for (domain, split), rows in role.items() if split == "DESC_B"
    }
    updates = grouped(read_csv("results/h1/updates.csv"), "domain", "seed")
    packages, acquisition, inventory = {}, {}, {}
    for row in read_csv("results/h1/checkpoints.csv"):
        if int(row["step"]) != 8:
            continue
        path = Path(row["payload"])
        raw = path.read_bytes()
        if digest(path) != row["sha256"] or len(raw) != int(row["bytes"]):
            raise ValueError(f"Corrupt payload: {path}")
        payload = decode_payload(raw)
        domain, seed = row["domain"], int(row["seed"])
        ids = [r["parent"] for r in updates[domain, str(seed)] if r["updated"] == "True"]
        adapt = {r["parent_id"] for r in role[domain, "ADAPT"]}
        if (set(ids) != adapt or len(ids) != 8 or payload["parents"] != ids
                or row["contributors"].split("|") != ids or (payload["step"], payload["seed"]) != (8, seed)):
            raise ValueError(f"Wrong acquisition history: {path}")
        stats = describe([vectors[parent] for parent in ids])
        np.testing.assert_array_equal(stats[0], payload["mean"].numpy())
        np.testing.assert_array_equal(stats[1], payload["variance"].numpy())
        packages[domain, seed] = payload
        acquisition[domain, seed] = stats
        inventory[domain, seed] = {
            "donor": domain, "seed": seed, "package": str(path), "bytes": len(raw),
            "sha256": row["sha256"], "timestamp_ns": int(payload["timestamp_ns"]),
            "contributors": "|".join(ids), "steps": 8,
        }
    if len(packages) != 24:
        raise ValueError("Incomplete step-8 adapter bank")
    save_csv(folder / "payloads.csv", list(inventory.values()))

    def distance(a, b):
        d = symmetric_kl(a, b, eps)
        x, y = np.maximum(a[1], eps), np.maximum(b[1], eps)
        delta = np.square(a[0] - b[0])
        kl_ab = 0.5 * np.sum(np.log(y / x) + (x + delta) / y - 1)
        kl_ba = 0.5 * np.sum(np.log(x / y) + (y + delta) / x - 1)
        np.testing.assert_allclose(d, (kl_ab + kl_ba) / 2, rtol=1e-12, atol=1e-12)
        return float(d), float(compatibility(d, tau))

    # Freeze all compatibility scores before any label arrays are opened.
    scores = {}
    history = {(r["domain"], "ADAPT"): r["event"] for r in parents if r["split"] == "ADAPT"}
    for domain, desc in target.items():
        scores[domain, "source", 0] = distance(desc, source)
        for (donor, seed), stats in acquisition.items():
            scores[domain, donor, seed] = distance(desc, stats)
    save_csv(folder / "compatibility_before_scoring.csv", [
        dict(target=t, candidate=d, seed=s, D_sym=value[0], K=value[1])
        for (t, d, s), value in scores.items()
    ])
    return scores, inventory, history, len(source_ids)


def check_tile_index(tiles, parents):
    parent_by_id = {r["parent_id"]: r for r in parents}
    descriptor_roles = {"ADAPT", "DESC_B"}
    if len(tiles) != 460 or len({r["rgb"] for r in tiles}) != 460:
        raise ValueError("Missing or duplicated TEST tile")
    observed = {r["parent"] for r in tiles}
    expected = {r["parent_id"] for r in parents if r["split"] == "TEST" and r["target"] == "test"}
    if observed != expected:
        raise ValueError("TEST parent mismatch")
    for row in tiles:
        parent = parent_by_id[row["parent"]]
        if (row["target"], row["group"]) != (parent["domain"], parent["group"]):
            raise ValueError("TEST target/group mismatch")
    if len({r["post_rgb_sha256"] for r in parents}) != len(parents):
        raise ValueError("Duplicate original RGB in locked library")
    split_by_group = grouped(parents, "group")
    if any(len({r["split"] for r in group}) != 1 for group in split_by_group.values()):
        raise ValueError("Geographic group crosses roles")
    pixels = {r["parent_id"]: r for r in read_csv("results/h1_audit/pixels.csv")}
    retained = {
        pixels[r["parent_id"]][f"tile{i}"]
        for r in parents if r["split"] in descriptor_roles for i in range(4)
    }
    if retained & {r["rgb"] for r in tiles}:
        raise ValueError("Descriptor/test RGB overlap")
    source_tiles = {r["rgb_sha256"] for r in read_csv("results/transfer/splits/tiles.csv")
                    if r["role"] in {"TRAIN", "SOURCE_VAL"}}
    if source_tiles & {r["rgb"] for r in tiles}:
        raise ValueError("Source/test tile overlap")
    return dict(test_parents=len(observed), test_tiles=len(tiles),
                geographic_groups=len({r["group"] for r in tiles}),
                exact_source_test_tile_overlap=0, exact_descriptor_test_tile_overlap=0)


def archive_predictions(folder, tiles, smoke, evaluator=None):
    import hashlib
    if evaluator is None:
        from kaho_source import coco_metrics
        evaluator = coco_metrics

    rows_by_target = grouped(tiles, "target")
    indexed = read_csv("results/h1_test/inference.csv")
    if len(indexed) != 150 or len({(r["target"], r["model"], r["seed"]) for r in indexed}) != 150:
        raise ValueError("Incomplete prediction index")
    folder.joinpath("predictions").mkdir(exist_ok=True)
    folder.joinpath("labels").mkdir(exist_ok=True)
    metrics, result_rows = {}, []
    for (target,), rows in rows_by_target.items():
        if smoke and target != SMOKE_TARGET:
            continue
        labels = []
        for row in rows:
            with np.load(row["file"], allow_pickle=False) as item:
                truth = item["truth"]
                if hashlib.sha256(item["image"].tobytes()).hexdigest() != row["rgb"]:
                    raise ValueError(f"Changed RGB: {row['file']}")
            if (hashlib.sha256(truth.tobytes()).hexdigest() != row["labels_sha"]
                    or truth.shape != (int(row["boxes"]), 5) or not np.isfinite(truth).all()):
                raise ValueError(f"Changed labels: {row['file']}")
            labels.append(truth)
        np.savez_compressed(folder / "labels" / f"{target}.npz",
                            boxes=np.concatenate(labels), counts=np.asarray(list(map(len, labels))))
        for row in indexed:
            if row["target"] != target:
                continue
            model, seed = row["model"], int(row["seed"])
            if smoke and model != "source" and (seed != SMOKE_SEED or model not in (*SMOKE_DONORS, target)):
                continue
            name = f"{target}__{model}_{seed}.npz"
            src = Path("results/h1_test/predictions") / name
            if digest(src) != row["sha256"]:
                raise ValueError(f"Changed prediction archive: {name}")
            blob = src.read_bytes()
            dst = folder / "predictions" / name
            if not dst.exists() or digest(dst) != row["sha256"]:
                dst.write_bytes(blob)
            with np.load(dst, allow_pickle=False) as pred:
                boxes, counts = pred["boxes"], pred["counts"]
            if (not np.issubdtype(counts.dtype, np.integer) or len(counts) != len(rows)
                    or (counts < 0).any() or (counts > 100).any() or counts.sum() != len(boxes)
                    or boxes.shape != (int(row["detections"]), 6)
                    or not np.isfinite(boxes).all() or not np.all(boxes[:, 5] == 0)):
                raise ValueError(f"Invalid archived inference: {name}")
            split = np.split(boxes, np.cumsum(counts)[:-1])
            start = perf_counter()
            metric = evaluator(labels, split)
            if metric["detections"] == 0:
                metric["precision"] = None
            result = dict(target=target, model=model, seed=seed, frames=len(rows),
                          annotations=sum(map(len, labels)), prediction_sha256=row["sha256"],
                          archived_inference_s=float(row["seconds"]), evaluation_s=perf_counter() - start,
                          prediction_file=f"predictions/{name}", **metric)
            metrics[target, model, seed] = result
            result_rows.append(result)
        save_csv(folder / "evaluations.csv", result_rows)
        print(f"Scored {target}: {len(result_rows)} model blocks so far", flush=True)
    return metrics


def make_matrix(metrics, scores, inventory, history, source_n, cutoff, seeds, smoke):
    sites = sorted({target for target, _, _ in metrics})
    donors = sorted({name for name, seed in inventory})
    rows = []
    for target in sites:
        candidates = SMOKE_DONORS if smoke else [donor for donor in donors if donor != target]
        for seed in ([SMOKE_SEED] if smoke else seeds):
            newest = max(inventory[d, seed]["timestamp_ns"] for d in (*candidates, target))
            for state in STATES:
                own_model, own_seed = ("source", 0) if state == "fresh" else (target, seed)
                own = metrics[target, own_model, own_seed]
                own_d, own_k = scores[target, own_model, own_seed]
                for donor in candidates:
                    after = metrics[target, donor, seed]
                    d, k = scores[target, donor, seed]
                    package = inventory[donor, seed]
                    rows.append(dict(
                        site=history[target, "ADAPT"], target=target, donor_site=history[donor, "ADAPT"],
                        handoff=f"{target}/step8/order{seed}", receiver=state, seed=seed, donor=donor,
                        candidate_available=True, absolute_threshold_pass=k >= cutoff,
                        positive_delta_k=k > own_k, diagnostic_eligible=k >= cutoff and k > own_k,
                        cutoff=cutoff, own_model=own_model, checkpoint_sha256=package["sha256"],
                        archived_package_timestamp_ns=package["timestamp_ns"],
                        logical_snapshot_after_ns=newest, live_decision_timestamp_ns=None,
                        own_descriptor_n=source_n if state == "fresh" else 8,
                        target_descriptor_n=8, donor_descriptor_n=8, eval_tiles=own["frames"],
                        eval_boxes=own["annotations"], D_sym=d, K_Bk=k, D_own=own_d, K_own=own_k, DeltaK=k-own_k,
                        AP_own=own["map50_95"], AP_after=after["map50_95"],
                        DeltaAP_pp=100*(after["map50_95"]-own["map50_95"]),
                        AP50_own=own["map50"], AP50_after=after["map50"],
                        precision_own=own["precision"], precision_after=after["precision"],
                        recall_own=own["recall"], recall_after=after["recall"],
                        own_prediction_file=own["prediction_file"],
                        donor_prediction_file=after["prediction_file"],
                        transfer_payload_bytes=package["bytes"], live_transfer_delay_s=None,
                    ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--scope", choices=("smoke", "all"), default="all")
    args = parser.parse_args()
    run = args.run.resolve()
    lock = validate_lock(run)
    repo_python(run)
    conf = read_json("configs/13_test.yaml")
    floor = read_json("configs/11_h1.yaml")
    calibration = read_json("results/h1_validation/calibration.json")
    if (floor["epsilon"], floor["diagnostic_tau"]) != (calibration["epsilon"], calibration["tau"]):
        raise ValueError("Calibration and descriptor settings differ")
    folder = run / ("satellite_smoke" if args.scope == "smoke" else "satellite_h1")
    folder.mkdir(exist_ok=True)
    parents = read_csv("results/h1/locked_parents.csv")
    tiles = read_csv("results/h1_test/tiles.csv")
    audit = check_tile_index(tiles, parents)
    scores, inventory, history, source_n = descriptors_and_payloads(
        folder, parents, floor["epsilon"], floor["diagnostic_tau"])
    smoke = args.scope == "smoke"
    metrics = archive_predictions(folder, tiles, smoke)
    rows = make_matrix(metrics, scores, inventory, history, source_n, calibration["zeta"], conf["seeds"], smoke)
    expected = 6 if smoke else 252
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} donor comparisons")
    save_csv(folder / "donor_matrix.csv", rows)
    save_csv(folder / "negative_transfers.csv",
             sorted((row for row in rows if row["DeltaAP_pp"] < 0), key=lambda r: -r["K_Bk"]), list(rows[0]))
    save_json(folder / "audit.json", dict(
        **audit, evaluated_model_blocks=len(metrics), donor_rows=len(rows), label_source="xBD clipped footprints",
        descriptor_dimension=896, source_descriptor_n=source_n, eps=floor["epsilon"], tau=floor["diagnostic_tau"],
        validation_threshold=calibration["zeta"], protocol_sha256=lock["protocol_sha256"],
        completed_utc=datetime.now(timezone.utc).isoformat(), evidence="frozen satellite prediction replay",
        archived_live_return_or_camera_timing=False, raw_index=str(REPO / "results/h1_test/tiles.csv"),
    ))


if __name__ == "__main__":
    main()
