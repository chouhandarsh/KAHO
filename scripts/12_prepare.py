"""CPU preparation of the two validation grids only."""
import csv,hashlib,importlib,json
from collections import Counter
from pathlib import Path
from PIL import Image
import numpy as np

out=Path("results/h1_validation")
conf=json.loads(Path("configs/12_validation.yaml").read_text(encoding="utf-8-sig"))
allowed={"midwest-flooding","santa-rosa-wildfire"}


def read(path):
    with open(path,encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(name,records):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def guard():
    if set(conf["targets"])!=allowed or conf["split"]!="VAL":
        raise ValueError("Validation only")
    for path,digest in conf["pins"].items():
        if sha(Path(path).read_bytes())!=digest:
            raise ValueError("Pin mismatch "+path)
    rows=[r for r in read("results/h1/locked_parents.csv") if r["target"]=="validation"]
    if {r["domain"] for r in rows}!=allowed or any(r["event"]!=r["domain"] for r in rows):
        raise ValueError("Target isolation failed")
    return rows


def main():
    prep=importlib.import_module("04_transfer_splits")
    out.mkdir(exist_ok=True,parents=True)
    cache=Path("data/h1_validation")
    cache.mkdir(parents=True,exist_ok=True)
    pixels={r["parent_id"]:r for r in read("results/h1_audit/pixels.csv")}
    if sha(Path("results/h1_audit/pixels.csv").read_bytes())!=json.loads(Path("configs/11_h1.yaml").read_text(encoding="utf-8-sig"))["pins"]["results/h1_audit/pixels.csv"]:
        raise ValueError("Tile inventory changed")
    records=[]
    for r in guard():
        if r["split"]!="VAL":
            continue
        pid=r["parent_id"]
        path=Path("data/raw/xbd/test/images")/(pid+"_post_disaster.png")
        with Image.open(path) as im:
            image=im.convert("RGB")
        if sha(image.tobytes())!=r["post_rgb_sha256"]:
            raise ValueError(pid)
        doc=json.loads((path.parent.parent/"labels"/(path.stem+".json")).read_bytes())
        if doc["metadata"]["img_name"]!=path.name:
            raise ValueError("Wrong annotation")
        boxes=prep.convert(doc["features"]["xy"],Counter())
        for i,labels in enumerate(boxes):
            x,y=512*(i%2),512*(i//2)
            tile=image.crop((x,y,x+512,y+512))
            expected=pixels[pid]["tile"+str(i)]
            if expected=="blank" and not labels and tile.getbbox() is None:
                continue
            if sha(tile.tobytes())!=expected:
                raise ValueError("Tile mismatch")
            loc=cache/f"{pid}_{i}.npz"
            truth=np.array([s.split() for s in labels],dtype=np.float32).reshape(-1,5)
            np.savez(loc,image=np.asarray(tile),truth=truth)
            records.append(dict(target=r["domain"],parent=pid,group=r["group"],quadrant=i,
                                file=loc.as_posix(),rgb=expected,labels_sha=sha(truth.tobytes()),boxes=len(labels)))
    for d,expected in zip(sorted(allowed),[(21,82,273),(28,108,2304)]):
        subset=[r for r in records if r["target"]==d]
        counts=(len({r["parent"] for r in subset}),len(subset),sum(r["boxes"] for r in subset))
        if expected!=counts:
            raise ValueError("Audit mismatch")
        print(d,counts,flush=True)
    write("tiles.csv",records)


if __name__=="__main__":
    main()
