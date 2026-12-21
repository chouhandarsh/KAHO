"""Freeze compatibility and replay all locked blocks with fresh GPU models."""
import gc
import hashlib
import os
import sys
from importlib import import_module
from time import perf_counter

import numpy as np

from inputs import (ARCHIVE, ARMS, CUTOFF, EPSILON, LOCK, OUT, REPO, TARGETS,
                    TAU, digest, metadata, name, read_csv, read_json, repo_python,
                    save_csv, save_json)
from h1 import check_tile_index, descriptors_and_payloads


def freeze_scores(parents):
    from kaho_similarity import describe

    scores, inventory, _, source_n = descriptors_and_payloads(OUT, parents, EPSILON, TAU)
    original = read_csv(REPO / "results" / "h1" / "compatibility.csv")
    diagnostics = {(r["target"], r["donor"], int(r["seed"])): r
                   for r in original if r["target"] in TARGETS and int(r["step"]) == 8}
    distances = import_module("12_analysis").distances
    with np.load(REPO / "results" / "h1" / "h0.npz") as archive:
        vectors = dict(zip(archive["ids"].tolist(), archive["features"]))
    roles = {}
    for r in parents:
        if r["parent_id"] in vectors:
            roles.setdefault((r["domain"], r["split"]), []).append(vectors[r["parent_id"]])
    result = []
    for target in TARGETS:
        right = roles[target, "DESC_B"]
        for donor, seed in ARMS[1:]:
            key = target, donor, seed
            d, k = scores[key]
            diagnostic = diagnostics[key]
            np.testing.assert_allclose([d, k], [float(diagnostic["D"]), float(diagnostic["K"])],
                                       rtol=1e-12, atol=1e-12)
            left = [vectors[i] for i in inventory[donor, seed]["contributors"].split("|")]
            donor_floor = int((describe(left)[1] < EPSILON).sum())
            receiver_floor = int((describe(right)[1] < EPSILON).sum())
            result.append(dict(
                target=target, donor=donor, order=seed, step=8, D_sym=d, K=k,
                K_own=scores[target, target, seed][1], DeltaK=k-scores[target, target, seed][1],
                threshold=CUTOFF, accepted=k >= CUTOFF, donor_originals=len(left),
                receiver_originals=len(right), dimension=len(left[0]), donor_floored=donor_floor,
                receiver_floored=receiver_floor, historical_floored=int(diagnostic["floored"]),
                distance_mean_term=float(diagnostic["mean_term"]),
                top_dimension_share=float(diagnostic["top_dimension_share"]),
                payload_sha256=inventory[donor, seed]["sha256"], **distances(left, right)))
    path = OUT / "frozen_scores.csv"
    save_csv(path, result)
    print("Compatibility frozen before scoring", digest(path), flush=True)
    return inventory, source_n


def main():
    import torch
    import torchvision

    dependency_path = os.environ.get("KAHO_YOLO_PACKAGES")
    if dependency_path:
        sys.path.append(dependency_path)
    import ultralytics
    from kaho_source import cfg as source_cfg, predict
    from kaho_tta import System, check_state, decode_payload, restore

    hashes, parents, tiles = metadata()
    boundary = check_tile_index(tiles, parents)
    inventory, source_n = freeze_scores(parents)
    score_digest = digest(OUT / "frozen_scores.csv")
    packages = {key: decode_payload((REPO / r["package"]).read_bytes())
                for key, r in inventory.items()}
    source = System().requires_grad_(False)
    assert source.base.names == {0: "building"} and torch.are_deterministic_algorithms_enabled()
    assert (source_cfg["conf"], source_cfg["nms"], source_cfg["max_det"],
            source_cfg["pr_conf"]) == (0.001, 0.70, 100, 0.25)
    source_state = source.base.state_dict()
    source_buffers = dict(source.base.named_buffers())
    clean_adapters = source.adapters.state_dict()
    reference = {(r["target"], r["model"], int(r["seed"])): r
                 for r in read_csv(ARCHIVE / "inference.csv")}
    assert len(reference) == len(TARGETS) * len(ARMS)
    out = OUT / "predictions"
    out.mkdir(exist_ok=True)
    progress = OUT / "replay_index.csv"
    prior = {(r["target"], r["model"], int(r["seed"])): r
             for r in read_csv(progress)} if progress.exists() else {}
    logs = []
    for target in TARGETS:
        rows = [r for r in tiles if r["target"] == target]
        images = torch.empty((len(rows), 3, 512, 512), dtype=torch.uint8, device="cuda")
        for j, r in enumerate(rows):
            with np.load(REPO / r["file"]) as data:
                image = data["image"]
            if hashlib.sha256(image.tobytes()).hexdigest() != r["rgb"]:
                raise ValueError("RGB manifest mismatch")
            images[j].copy_(torch.from_numpy(image).permute(2, 0, 1))
        for donor, seed in ARMS:
            key = target, donor, seed
            filename = name(*key)
            path = out / filename
            reference_path = ARCHIVE / "predictions" / filename
            reference_hash = digest(reference_path)
            assert reference_hash == reference[key]["sha256"]
            if key in prior:
                record = prior[key]
                if (record["sha256"] != digest(path) or record["reference_sha256"] != reference_hash
                        or record["frozen_scores_sha256"] != score_digest):
                    raise ValueError(f"Changed replay input {key}")
                logs.append(record)
                continue
            model = System().requires_grad_(False)
            assert not any(p.requires_grad for p in model.parameters())
            check_state(source_state, model.base.state_dict(), exact=True)
            check_state(source_buffers, dict(model.base.named_buffers()), exact=True)
            adapters = clean_adapters
            if seed:
                payload = packages[donor, seed]
                restore(model, payload)
                adapters = payload["adapters"]
            started = perf_counter()
            predictions = predict(model, images)
            seconds = perf_counter() - started
            check_state(source_state, model.base.state_dict(), exact=True)
            check_state(source_buffers, dict(model.base.named_buffers()), exact=True)
            check_state(adapters, model.adapters.state_dict(), exact=True)
            boxes = np.concatenate(predictions)
            counts = np.array(list(map(len, predictions)))
            assert len(counts) == len(rows) and counts.max() <= 100
            assert np.isfinite(boxes).all() and np.all(boxes[:, 5] == 0)
            with np.load(reference_path) as ref:
                np.testing.assert_array_equal(counts, ref["counts"])
                np.testing.assert_array_equal(boxes, ref["boxes"])
            np.savez(path, boxes=boxes, counts=counts)
            logs.append(dict(target=target, model=donor, seed=seed, tiles=len(counts),
                             detections=len(boxes), seconds=seconds, sha256=digest(path),
                             reference_sha256=reference_hash,
                             frozen_scores_sha256=score_digest, bitwise_prediction_match=True))
            save_csv(progress, logs)
            del model
            gc.collect()
        print(target, len(logs), "verified fresh-model blocks", flush=True)
    save_json(OUT / "gpu_verification.json", dict(
        locked_inputs=hashes, frozen_protocol_sha256=digest(LOCK / "PROTOCOL.md"),
        config_sha256=digest(REPO / "configs" / "13_test.yaml"), **boundary,
        payload_count=len(inventory), source_descriptor_originals=source_n,
        fresh_model_blocks=len(logs), exact_archive_prediction_blocks=len(logs),
        device=torch.cuda.get_device_name(), torch=str(torch.__version__),
        ultralytics=ultralytics.__version__, cuda=torch.version.cuda, deterministic=True,
        precision="FP32", source_classes={0: "building"}, frozen_scores_sha256=score_digest,
        all_base_parameters_and_named_buffers_unchanged=True, exact_adapter_restore=True))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    repo_python(OUT)
    main()
