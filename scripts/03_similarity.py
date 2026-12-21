"""Frozen-feature diagnostic only. This stage uses no boxes, adaptation or evaluation labels."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from kaho_similarity import check_partition, partition

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "similarity"
CFG = json.loads((ROOT / "configs/03_similarity.yaml").read_text(encoding="utf8"))
ROLES = ("CA_A", "CA_B", "DESC_B")


def manifest():
    path = ROOT / "audit/xbd/parents.csv"
    with path.open(encoding="utf8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["parent_id"])
    for r in rows:
        for k in ("west", "south", "east", "north"):
            r[k] = float(r[k])
    details = partition(rows, CFG)
    check_partition(rows)
    counts = Counter(r["role"] for r in rows)
    logging.info("Checked parent IDs, paths, RGB hashes and bounds. Counts %s", counts)
    logging.info("Footprints %s", details)
    if counts["CA_A"] != counts["CA_B"] or counts["CA_A"] != CFG["source_group_n"] or counts["DESC_B"] != CFG["descriptor_n"]:
        raise RuntimeError("Required group size unavailable")
    out = OUT / "manifest.csv"
    fields = ["parent_id", "role", "component", "panel", "event", "disaster_type", "post_catalog",
              "post_date", "post_image", "post_rgb_sha256", "west", "south", "east", "north"]
    trimmed = [{k: str(r[k]) for k in fields} for r in rows]
    if out.exists():
        with out.open(encoding="utf8") as f:
            if list(csv.DictReader(f)) != trimmed:
                raise RuntimeError("Frozen manifest differs. Create a separate experiment directory.")
    else:
        with out.open("x", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(trimmed)
    return [r for r in rows if r["role"] in ROLES]


def load_visdrone():
    import torch
    from torch import nn
    ckpt = Path(CFG["checkpoint"]).expanduser()
    if hashlib.sha256(ckpt.read_bytes()).hexdigest() != CFG["sha256"]:
        raise ValueError("Checkpoint checksum differs from the pinned VisDrone model")
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".cache/yolo")
    os.environ["YOLO_OFFLINE"] = "true"
    # Use the host's existing Ultralytics library without altering the GPU environment.
    if CFG.get("extra_library_dir"):
        sys.path.append(str(Path(CFG["extra_library_dir"]).expanduser()))
    import ultralytics
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.nn.modules import Conv, C2f, Bottleneck, SPPF, Concat, Detect, DFL
    allow = [DetectionModel, Conv, C2f, Bottleneck, SPPF, Concat, Detect, DFL, nn.Sequential,
             nn.Conv2d, nn.BatchNorm2d, nn.SiLU, nn.ModuleList, nn.MaxPool2d, nn.Upsample]
    with torch.serialization.safe_globals(allow):
        checkpoint = torch.load(ckpt, weights_only=True, map_location="cpu")
    model = checkpoint["model"].float().eval().requires_grad_(False)
    return model, checkpoint["version"]


def load_encoder():
    import torch
    model, version = load_visdrone()
    import ultralytics
    layers = model.model[:max(CFG["backbone_layers"])+1]
    if any(layer.f != -1 for layer in layers):
        raise ValueError("Unexpected non-sequential backbone")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(CFG["partition_seed"])
    env = dict(torch=torch.__version__, ultralytics=ultralytics.__version__, checkpoint_version=version,
               class_names=model.names, gpu=torch.cuda.get_device_name(), backbone_parameters=sum(x.numel() for x in layers.parameters()),
               sha256=CFG["sha256"], backbone_trainable=sum(x.numel() for x in layers.parameters() if x.requires_grad))
    logging.info("Frozen encoder %s", env)
    (OUT / "encoder.json").write_text(json.dumps(env, indent=2), encoding="utf8")
    return layers.cuda().eval()


def acquisition_metadata(rows):
    fields = ["role", "sensor", "catalog_id", "capture_date", "off_nadir_angle", "sun_elevation", "pan_resolution"]
    counts = Counter()
    for row in rows:
        path = ROOT / row["post_image"].replace("/images/", "/labels/").replace(".png", ".json")
        metadata = json.loads(path.read_text(encoding="utf8"))["metadata"]
        counts[(row["role"], *(metadata[k] for k in fields[1:]))] += 1
    with (OUT / "acquisitions.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(fields + ["originals"])
        for key, n in sorted(counts.items()):
            writer.writerow((*key, n))


def tile_input(row):
    with Image.open(ROOT / row["post_image"]) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if hashlib.sha256(a.tobytes()).hexdigest() != row["post_rgb_sha256"]:
        raise ValueError("Image changed " + row["parent_id"])
    s = CFG["tile_size"]
    if a.shape != (2*s, 2*s, 3):
        raise ValueError("Expected four native-resolution tiles")
    return a.reshape(2, s, 2, s, 3).transpose(0, 2, 4, 1, 3).reshape(4, 3, s, s)


def encode(layers, batch):
    import torch
    with torch.inference_mode():
        x = torch.from_numpy(np.stack(batch)).flatten(0, 1).contiguous().cuda().float() / 255
        pooled = []
        for i, layer in enumerate(layers):
            x = layer(x)
            if i in CFG["backbone_layers"]:
                pooled.append(x.mean(dim=(2, 3)))
        # Four quadrants contribute a single vector per original. No tile is a replicate.
        vectors = torch.cat(pooled, dim=1).reshape(len(batch), 4, -1).mean(dim=1)
        return vectors.cpu().numpy()


def cached_features(rows, verify_cache=False):
    ids = np.array([r["parent_id"] for r in rows])
    settings = {k: CFG[k] for k in ("sha256", "backbone_layers", "tile_size", "feature_dim")}
    settings.update(version="rgb01-nativeres-4tiles-gap-parentmean-v1",
                    hashes=[r["post_rgb_sha256"] for r in rows])
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    path = OUT / "features.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            if f["key"].item() != key or not np.array_equal(ids, f["parent_id"]):
                raise ValueError("Feature cache does not match inputs")
            x = f["features"]
        logging.info("Restored %d cached parent vectors", len(x))
    if not path.exists() or verify_cache:
        layers = load_encoder()
        chunks, step = [], CFG["batch_parents"]
        for start in range(0, len(rows), step):
            batch = [tile_input(r) for r in rows[start:start+step]]
            result = encode(layers, batch)
            if start == 0:
                np.testing.assert_array_equal(result, encode(layers, batch))
                logging.info("First batch deterministic repeat passed")
            chunks.append(result)
            if (start+step) % 50 == 0:
                logging.info("Processed %d parents", start+step)
        new_x = np.concatenate(chunks)
        if path.exists():
            np.testing.assert_array_equal(x, new_x)
            logging.info("All cached feature vectors exactly matched fresh GPU extraction")
        x = new_x
        if not np.isfinite(x).all() or x.shape != (len(rows), CFG["feature_dim"]):
            raise RuntimeError("Bad encoder output")
        if not path.exists():
            np.savez_compressed(path, key=key, features=x, parent_id=ids)
            logging.info("Saved %s features", x.shape)
    if not np.isfinite(x).all() or x.shape != (len(rows), CFG["feature_dim"]):
        raise ValueError("Bad cache")
    return x.astype(np.float64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--verify-cache", action="store_true", help="Compare cached feature vectors to fresh inference")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(OUT / "run.log")])
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    chosen = manifest()
    data = cached_features(chosen, args.verify_cache)
    if not args.cache_only:
        acquisition_metadata(chosen)
        from similarity_report import analyze
        analyze(chosen, data, CFG, OUT)

