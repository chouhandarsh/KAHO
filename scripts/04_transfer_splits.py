"""Prepare the single-event handoff pilot. Run from the repository root."""
import csv
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import from_wkt, make_valid, box
from kaho_similarity import components, check_partition

OUT = Path("results/transfer/splits")
DATA = Path("data/transfer")
CFG = json.loads(Path("configs/04_transfer.yaml").read_text())
SIZE = CFG["tile"]
LABELED = {"TRAIN", "SOURCE_VAL", "VAL", "STREAM", "TEST"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def assign(rows, sizes, rng):
    groups, _ = components(rows)
    cuts = np.cumsum(list(sizes.values()))
    if cuts[-1] != len(rows):
        raise ValueError("Unexpected candidate count")
    for _ in range(10000):
        order = rng.permutation(len(groups))
        ends = np.cumsum([len(groups[i]) for i in order])
        if set(cuts).issubset(ends):
            break
    else:
        raise ValueError("Cannot allocate intact overlap groups")
    for i, end in zip(order, ends):
        for row in groups[i]:
            row["role"] = list(sizes)[np.searchsorted(cuts, end)]


def partition():
    with open("audit/xbd/parents.csv") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["parent_id"])
    with open("results/similarity/manifest.csv") as f:
        prior = list(csv.DictReader(f))
    if len(rows) != 933 or len(prior) != len(rows):
        raise ValueError("Incomplete inventory")
    for r, old in zip(rows, prior):
        for k in ("west","south","east","north"):
            r[k] = float(r[k])
        if any(str(r[k]) != old[k] for k in old if k in r):
            raise ValueError("Prior manifest mismatch")
        r["prior"] = old["role"]
        r["role"] = "DESC_B" if old["role"] == "DESC_B" else "RESERVED"
    if sum(r["role"] == "DESC_B" for r in rows) != 32:
        raise ValueError("Descriptor count changed")
    rng = np.random.default_rng(CFG["seed"])
    assign([r for r in rows if r["event"] == "socal-fire"], CFG["source"], rng)
    assign([r for r in rows if r["prior"] == "FLORENCE_RESERVED"], CFG["target"], rng)
    check_partition(rows)
    for group in components(rows)[0]:
        for r in group:
            r["group"] = group[0]["parent_id"]
    return [r for r in rows if r["role"] != "RESERVED"]


def convert(features, stats):
    labels = [[] for _ in range(4)]
    for feature in features:
        if feature["properties"]["feature_type"] != "building":
            raise ValueError("Unexpected class")
        p = from_wkt(feature["wkt"])
        stats["polygons"] += 1
        if not p.is_valid:
            stats["repaired"] += 1
            p = make_valid(p)
        if p.is_empty or p.area <= 0:
            raise ValueError("Degenerate polygon")
        kept = 0
        for i in range(4):
            x, y = i%2*SIZE, i//2*SIZE
            part = p.intersection(box(x,y,x+SIZE,y+SIZE))
            if part.area <= 0:
                continue
            l,t,r,b = part.bounds
            if min(r-l,b-t) < CFG["min_side"]:
                stats["tiny_fragments"] += 1
                continue
            vals = ((l+r-2*x)/2, (t+b-2*y)/2, r-l, b-t)
            labels[i].append("0 " + " ".join(f"{v/SIZE:.10f}" for v in vals))
            kept += 1
        stats["discarded_polygons"] += int(kept == 0)
        stats["split_polygons"] += int(kept > 1)
    return labels


def save_csv(name, records):
    path = OUT / name
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    if path.exists() and path.read_bytes() != temp.read_bytes():
        raise ValueError("Frozen manifest changed " + name)
    temp.replace(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(), logging.FileHandler(OUT/"prepare.log")])
    rows = partition()
    save_csv("parents.csv", rows)
    summary, tiles, seen, excluded = {}, [], {}, []
    for role in sorted({r["role"] for r in rows}):
        subset = [r for r in rows if r["role"] == role]
        stats = Counter(parents=len(subset), components=len({r["group"] for r in subset}))
        if stats["components"] < CFG["min_components"]:
            raise ValueError("Too few geographic groups " + role)
        folder = DATA/"images"/role
        folder.mkdir(exist_ok=True, parents=True)
        for row in subset:
            path = Path(row["post_image"])
            with Image.open(path) as im:
                rgb = im.convert("RGB")
            if rgb.size != (2*SIZE,2*SIZE) or digest(rgb.tobytes()) != row["post_rgb_sha256"]:
                raise ValueError("Input changed " + str(path))
            if role in LABELED:
                ann = path.parent.parent/"labels"/(path.stem+".json")
                doc = json.loads(ann.read_bytes())
                if doc["metadata"]["img_name"] != path.name:
                    raise ValueError("Annotation mismatch")
                labels = convert(doc["features"]["xy"], stats)
                stats["positive_parents"] += int(any(labels))
            for i in range(4):
                x,y = i%2*SIZE,i//2*SIZE
                crop = rgb.crop((x,y,x+SIZE,y+SIZE))
                sha = digest(crop.tobytes())
                if crop.getbbox() is None:
                    if role == "DESC_B" or (role in LABELED and labels[i]):
                        raise ValueError("Blank descriptor or annotated tile " + path.name)
                    excluded.append(dict(parent_id=row["parent_id"], role=role, quadrant=i,
                                         rgb_sha256=sha, reason="all RGB samples zero"))
                    stats["blank_excluded"] += 1
                    continue
                if seen.setdefault(sha,role) != role:
                    raise ValueError("Duplicate tile across splits " + path.name)
                image = folder/f"{path.stem}_{i}.png"
                label = DATA/"labels"/role/(image.stem+".txt")
                crop.save(image,compress_level=1)
                label_hash = ""
                if role in LABELED:
                    label.parent.mkdir(exist_ok=True,parents=True)
                    label.write_bytes("".join(s+"\n" for s in labels[i]).encode())
                    label_hash = digest(label.read_bytes())
                    stats["boxes"] += len(labels[i])
                    stats["empty_tiles"] += int(not labels[i])
                elif label.exists():
                    raise ValueError("Unexpected label " + str(label))
                stats["tiles"] += 1
                tiles.append(dict(parent_id=row["parent_id"], role=role, quadrant=i, image=image.as_posix(),
                                  rgb_sha256=sha, label=label.as_posix() if label_hash else "", label_sha256=label_hash))
        logging.info("%s %s",role,dict(stats))
        if role in LABELED and stats["positive_parents"] < CFG["min_positive_parents_labeled"]:
            raise ValueError("Too few positive parents " + role)
        summary[role] = dict(stats)
    save_csv("tiles.csv",tiles)
    if excluded:
        save_csv("excluded.csv",excluded)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    logging.info("Completed %d originals, %d tiles",len(rows),len(tiles))


if __name__ == "__main__":
    main()
