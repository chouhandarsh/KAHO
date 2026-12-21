"""Verify xBD archives, extract original images/labels and check pre-split feasibility."""
import csv
import hashlib
import json
import logging
import math
import re
import tarfile
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audit" / "xbd"
RAW = ROOT / "data" / "raw" / "xbd"
CFG = yaml.safe_load((ROOT / "configs/02_inventory.yaml").read_text(encoding="utf8"))


def verify(key):
    meta = CFG["archives"][key]
    path = Path(CFG["input_dir"]).expanduser() / meta["filename"]
    if not path.exists() and path.suffix == ".tar":
        path = path.with_suffix(".tar.gz")
    hashes = {kind: hashlib.new(kind) for kind in ("sha1", "sha256")}
    with path.open("rb") as f:
        while block := f.read(2**21):
            for h in hashes.values():
                h.update(block)
    for kind, h in hashes.items():
        if h.hexdigest() != meta[kind]:
            raise ValueError(f"{path} failed {kind} verification")
    logging.info("Verified %s (%d bytes) SHA1 and SHA256", path, path.stat().st_size)
    return path


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def save_raw(path, data):
    if not path.resolve().is_relative_to(ROOT / "data"):
        raise ValueError(f"Unsafe destination {path}")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing file differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)


def extract(archive):
    # Only use original PNGs and JSON annotations. Ignore redundant raster targets.
    pattern = re.compile(r"test/(images|labels)/([a-z0-9-]+_[0-9]+)_(pre|post)_disaster\.(png|json)")
    labels, images, seen = {}, {}, set()
    with tarfile.open(archive, "r|gz", bufsize=2**20) as tf:
        for member in tf:
            if member.isdir() or member.name.startswith("test/targets/"):
                continue
            match = pattern.fullmatch(member.name)
            if not match or not member.isfile() or member.name in seen:
                raise ValueError(f"Duplicate or unexpected member {member.name}")
            seen.add(member.name)
            folder, parent, phase, ext = match.groups()
            if (folder, ext) not in {("images", "png"), ("labels", "json")}:
                raise ValueError(member.name)
            key = parent, phase
            path = RAW / member.name
            data = tf.extractfile(member).read()
            save_raw(path, data)
            if ext == "json":
                meta = json.loads(data)["metadata"]
                if meta["img_name"] != path.with_suffix(".png").name or meta["disaster"] != parent.split("_")[0]:
                    raise ValueError(f"Inconsistent metadata {member.name}")
                labels[key] = meta
            else:
                images[key] = path
    if not images or set(labels) != set(images):
        raise ValueError("Missing image or label")
    if {p for p, t in images if t == "pre"} != {p for p, t in images if t == "post"}:
        raise ValueError("Unpaired pre/post images")
    logging.info("Extracted and matched %d original PNGs and %d annotation files", len(images), len(labels))
    return labels, images


def inspect_pair(parent, labels, images, geo):
    rec = {"parent_id": parent}
    corners = []
    for phase in ("pre", "post"):
        key = parent, phase
        m, path = labels[key], images[key]
        if (m["disaster"], m["disaster_type"]) != (labels[parent, "post"]["disaster"],
                                                    labels[parent, "post"]["disaster_type"]):
            raise ValueError(f"Pre and post disagree on event or type at {parent}")
        rec.update(event=m["disaster"], disaster_type=m["disaster_type"])
        rec[phase + "_catalog"] = m["catalog_id"]
        rec[phase + "_date"] = m["capture_date"]
        rec[phase + "_image"] = path.relative_to(ROOT).as_posix()
        with Image.open(path) as im:
            if im.size != (m["width"], m["height"]) or im.size != (1024, 1024):
                raise ValueError(f"Unexpected image dimensions for {parent}")
            rec[phase + "_rgb_sha256"] = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
        (x, dx, rx, y, ry, dy), crs = geo[path.name]
        if rx or ry or not dx > 0 or not dy < 0 or not crs.startswith('GEOGCS["WGS 84"'):
            raise ValueError(f"Unexpected geotransform {path}")
        corners.append((x, y + 1024 * dy, x + 1024 * dx, y))
    a, b = corners
    rec.update(west=min(a[0], b[0]), south=min(a[1], b[1]), east=max(a[2], b[2]), north=max(a[3], b[3]))
    rec["max_corner_delta_px"] = max(math.hypot((a[i]-b[i])/dx, (a[j]-b[j])/dy)
                                     for i in (0, 2) for j in (1, 3))
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(OUT / "inventory.log"), logging.StreamHandler()])
    images_archive, transform_archive = verify("images"), verify("transforms")
    with tarfile.open(transform_archive) as tf:
        name = "xview_geotransforms.json"
        data = tf.extractfile(name).read()
        save_raw(RAW / name, data)
        geo = json.loads(data)
    labels, images = extract(images_archive)
    parents = sorted({p for p, phase in images})
    records = [inspect_pair(p, labels, images, geo) for p in parents]
    write_csv("parents.csv", records)
    groups = defaultdict(list)
    hashes = defaultdict(set)
    for row in records:
        groups[row["event"], row["disaster_type"]].append(row)
        for phase in ("pre", "post"):
            hashes[row[phase + "_rgb_sha256"]].add(row["parent_id"])
    minimum = sum(CFG["minimum_distinct_parents"].values())
    stats = [{"event": event, "disaster_type": kind, "paired_parents": len(g),
              "post_catalogs": len({r["post_catalog"] for r in g}),
              "below_necessary_bound": len(g) < minimum}
             for (event, kind), g in sorted(groups.items())]
    write_csv("events.csv", stats)
    small = [s["event"] for s in stats if s["below_necessary_bound"]]
    repeats = [sorted(v) for v in hashes.values() if len(v) > 1]
    summary = dict(pairs=len(records), events=len(groups), hazard_types=len({k for _, k in groups}),
                   matching_geotransforms=2 * len(records), shared_pixel_hash_groups=repeats,
                   pairs_offset_over_half_pixel=sum(r["max_corner_delta_px"] > .5 for r in records),
                   maximum_pair_offset_px=max(r["max_corner_delta_px"] for r in records),
                   necessary_parents=minimum, undersized_events=small, split_assigned=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    logging.info("Pre-split check %s", summary)
    if small or repeats:
        logging.error("STOP before splitting. Review undersized events and repeated pixels.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
