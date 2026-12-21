"""Re-extract frozen descriptors and run the archived adapter prefixes without updates."""
from collections import defaultdict
import argparse
import hashlib
import importlib
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_common import BASE, OUT, REPO, RUN, SEEDS, STEPS, digest, protect, read_csv, read_json, repo_python, save_csv, save_json


def sha(x):
    return hashlib.sha256(x).hexdigest()


def checkpoint_bank(system, legacy):
    from kaho_similarity import describe
    import torch

    with np.load("results/h1/h0.npz", allow_pickle=False) as data:
        features = dict(zip(data["ids"].tolist(), data["features"]))
    parents = read_csv("results/h1/locked_parents.csv")
    histories = defaultdict(list)
    for row in read_csv("results/h1/updates.csv"):
        histories[row["domain"], int(row["seed"])].append(row)
    for steps in histories.values():
        steps.sort(key=lambda r: int(r["step"]))
    index = {}
    verified = []
    initial = {name: tensor.detach().cpu().clone() for name, tensor in system.adapters.state_dict().items()}
    for row in read_csv("results/h1/checkpoints.csv"):
        domain, seed, step = row["domain"], int(row["seed"]), int(row["step"])
        path = Path(row["payload"])
        packet = path.read_bytes()
        if sha(packet) != row["sha256"] or len(packet) != int(row["bytes"]):
            raise ValueError(f"Wrong payload bytes: {path}")
        payload = legacy.decode_payload(packet)
        history = histories[domain, seed]
        eligible = [r["parent_id"] for r in parents if r["split"] == "ADAPT" and r["domain"] == domain]
        expected = np.random.default_rng(seed).permutation(eligible).tolist()
        used = [entry["parent"] for entry in history[:step] if entry["updated"] == "True"]
        if ([entry["parent"] for entry in history] != expected
                or payload["parents"] != used[-legacy.cfg["window"]:]
                or used != row["contributors"].split("|")
                or int(row["updates"]) != len(used)
                or (payload["seed"], payload["step"]) != (seed, step)):
            raise ValueError(f"Wrong donor/order/prefix: {path}")
        mean, var = describe([features[parent] for parent in payload["parents"]])
        np.testing.assert_array_equal(mean, payload["mean"].numpy())
        np.testing.assert_array_equal(var, payload["variance"].numpy())
        legacy.restore(system, payload)
        legacy.check_state(payload["adapters"], system.adapters.state_dict(), exact=True)
        change = torch.cat([(tensor - initial[key]).flatten() for key, tensor in payload["adapters"].items()])
        actual_l2 = float(change.norm())
        np.testing.assert_allclose(actual_l2, float(row["delta_l2"]), rtol=1e-7)
        verified.append(dict(domain=domain, seed=seed, step=step, contributors=len(used),
                             checkpoint_sha256=row["sha256"], adapter_l2=actual_l2,
                             tensor_entries=len(payload["adapters"]), timestamp_ns=int(payload["timestamp_ns"])))
        index[domain, seed, step] = payload
    if len(index) != 72 or len(verified) != 72:
        raise ValueError("Incomplete adapter library")
    # Check that a corrupted packet is rejected before any tensor is loaded.
    corrupt = bytearray(packet)
    corrupt[-1] ^= 1
    try:
        legacy.decode_payload(bytes(corrupt))
    except ValueError:
        pass
    else:
        raise AssertionError("Corrupted packet was accepted")
    save_csv(OUT / "checkpoint_verification.csv", verified)
    system.adapters.load_state_dict(initial, strict=True)
    return parents, features, index


def feature_audit(system, parents, cache, bank, legacy):
    import torch
    from PIL import Image
    from kaho_source import load_data

    lookup = {r["parent_id"]: r for r in read_csv("audit/xbd/parents.csv")}
    pixels = {r["parent_id"]: r for r in read_csv("results/h1_audit/pixels.csv")}
    net_features = {}
    keys = legacy.cfg["layers"]
    hooks = [
        system.base.model[key].register_forward_hook(
            lambda module, inputs, output, layer=key: net_features.__setitem__(layer, output)
        )
        for key in keys
    ]

    def forwards(tensor):
        system(tensor.float() / 255)
        observed = [net_features[k] for k in keys]
        return torch.cat([f.mean(dim=(2, 3)) for f in observed], dim=1), [tuple(f.shape[1:]) for f in observed]

    def tiles(pid):
        with Image.open(lookup[pid]["post_image"]) as source:
            rgb = np.asarray(source.convert("RGB"))
        if rgb.shape != (1024, 1024, 3) or sha(rgb.tobytes()) != lookup[pid]["post_rgb_sha256"]:
            raise ValueError(f"Original RGB mismatch: {pid}")
        quadrants = [rgb[i:i+512, j:j+512] for i in (0,512) for j in (0,512)]
        for index, tile in enumerate(quadrants):
            if sha(tile.tobytes()) != pixels[pid][f"tile{index}"]:
                raise ValueError(f"Quadrant hash mismatch: {pid}/{index}")
        return torch.from_numpy(np.stack(quadrants)).permute(0,3,1,2).contiguous().cuda()

    extracted = []
    system.bypass = True
    try:
        with torch.no_grad():
            for row in parents:
                pid = row["parent_id"]
                if pid not in cache:
                    continue
                values, shapes = forwards(tiles(pid))
                vector = values.mean(0).cpu().numpy()
                error = float(np.max(np.abs(vector - cache[pid])))
                extracted.append(dict(parent=pid, domain=row["domain"], split=row["split"],
                                      max_abs_error=error, exact=bool(np.array_equal(vector, cache[pid]))))
            if len(extracted) != 128:
                raise ValueError("Feature audit did not cover all donor and target originals")
            probe = tiles(extracted[0]["parent"])
            before = forwards(probe)[0].clone()
            legacy.restore(system, next(iter(bank.values())))
            after = forwards(probe)[0]
            bypass_same = bool(torch.equal(before,after))
            system.bypass = False
            unbypassed = forwards(probe)[0]
            bypass_nontrivial = bool(not torch.equal(before, unbypassed))
            system.bypass = True

            # Use the exact source TRAIN online batch layout, with a separate manual pool.
            x, _, train_rows = load_data("TRAIN")
            collection = [forwards(batch)[0].cpu() for batch in x.split(4)]
            train = torch.cat(collection)
            groups = defaultdict(list)
            for position, row in enumerate(train_rows):
                groups[row["parent_id"]].append(position)
            source = torch.load("checkpoints/tta/source_stats.pt", weights_only=True, map_location="cpu")
            ids = source["source_ids"]
            if len(ids) != 254 or any(len(groups[name]) != 4 for name in ids):
                raise ValueError("Wrong source descriptor population")
            pooled = train[[groups[name] for name in ids]].mean(dim=1)
            original = source["descriptor"]
            source_error = float((pooled-original).abs().max())
            np.save(OUT / "source_vectors.npy", original.numpy(), allow_pickle=False)
    finally:
        system.bypass = False
        system.features.clear()
        for hook in hooks:
            hook.remove()
    save_csv(OUT / "feature_verification.csv", extracted)
    result = dict(target_donor_originals=len(extracted), exact_originals=sum(r["exact"] for r in extracted),
                  target_donor_max_error=max(r["max_abs_error"] for r in extracted), source_originals=len(ids),
                  exact_source_originals=int((pooled==original).all(dim=1).sum()), source_max_error=source_error,
                  shapes=shapes, feature_dimension=896, input="RGB CHW float32 divided by 255",
                  bypass_invariant_under_install=bypass_same, restored_adapter_changes_unbypassed_features=bypass_nontrivial)
    save_json(OUT / "feature_verification.json", result)
    print("Descriptor audit:", result, flush=True)
    if not bypass_same or not bypass_nontrivial or max(result["target_donor_max_error"],source_error)>1e-5:
        raise ValueError("Cached feature or adapter-bypass check failed")


def predict_prefixes(system, archive, bank, legacy, resume):
    import torch
    from kaho_source import predict

    data = OUT / "predictions"
    data.mkdir(exist_ok=True)
    index_path = OUT / "prediction_blocks.csv"
    rows = read_csv("results/h1_test/tiles.csv")
    targets = sorted({r["target"] for r in rows})
    donors = sorted({key[0] for key in bank})
    entries = read_csv(index_path) if resume and index_path.exists() else []
    previous = {(r["target"],r["donor"],int(r["seed"]),int(r["step"])): r for r in entries}
    frozen = {key: value.detach().cpu().clone() for key,value in system.base.state_dict().items()}
    if system.base.names != {0:"building"} or any(p.requires_grad for p in system.base.parameters()):
        raise ValueError("Unexpected detector class or trainable source weights")

    for target in targets:
        selected = [r for r in rows if r["target"] == target]
        rgb = []
        for row in selected:
            with np.load(row["file"], allow_pickle=False) as item:
                image = item["image"]
            if sha(image.tobytes()) != row["rgb"]:
                raise ValueError("Test RGB changed")
            rgb.append(image)
        x = torch.from_numpy(np.stack(rgb)).permute(0,3,1,2).contiguous().cuda()
        for step in STEPS:
            for donor in donors:
                for seed in SEEDS:
                    key = (target,donor,seed,step)
                    if key in previous:
                        check = previous[key]
                        path = OUT / check["file"]
                        if digest(path) != check["sha256"]:
                            raise ValueError("Damaged saved prediction block")
                        continue
                    payload = bank[donor,seed,step]
                    legacy.restore(system,payload)
                    t0 = perf_counter()
                    preds = predict(system,x)
                    cuda_time = perf_counter()-t0
                    counts = np.asarray(list(map(len,preds)))
                    boxes = np.concatenate(preds)
                    equal = ""
                    if step == 8:
                        with np.load(archive / f"{target}__{donor}_{seed}.npz", allow_pickle=False) as ref:
                            equal = bool(np.array_equal(ref["counts"],counts) and np.array_equal(ref["boxes"],boxes))
                        if not equal:
                            raise ValueError(f"Step-8 replay disagrees with frozen archive: {key}")
                    path = data / f"{target}__{donor}__{seed}__s{step}.npz"
                    np.savez_compressed(path, boxes=boxes, counts=counts)
                    entries.append(dict(target=target,donor=donor,seed=seed,step=step,
                                        file=path.relative_to(OUT).as_posix(),sha256=digest(path),
                                        tiles=len(counts),detections=len(boxes),
                                        elapsed_s=cuda_time,step8_identical=equal))
            save_csv(index_path,entries)
            print(f"{target}: step {step} verified, {len(entries)} blocks saved",flush=True)
        legacy.check_state(frozen,system.base.state_dict(),exact=True)
    if len(entries)!=432:
        raise ValueError("Incomplete prefix replay")
    save_json(OUT / "gpu_replay.json",dict(blocks=len(entries),step8_identical=sum(str(r["step8_identical"])=="True" for r in entries),
              frozen_base_entries=len(frozen),torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
              peak_allocated_bytes=torch.cuda.max_memory_allocated(),no_updates_during_evaluation=True))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    protect()
    repo_python(OUT)
    legacy=importlib.import_module("kaho_tta")
    detector=legacy.System().requires_grad_(False)
    manifest,h0,payloads=checkpoint_bank(detector,legacy)
    feature_audit(detector,manifest,h0,payloads,legacy)
    predict_prefixes(detector,BASE/"predictions",payloads,legacy,args.resume)
