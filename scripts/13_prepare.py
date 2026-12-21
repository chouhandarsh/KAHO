"""Prepare only the locked TEST parents and verify the prior audit."""
from h1_test import guard,out,save,targets,sha,read
from pathlib import Path
import numpy as np
from PIL import Image
from collections import Counter
import json,importlib

def main():
    prep=importlib.import_module("04_transfer_splits")
    out.mkdir(exist_ok=True,parents=True)
    cache=Path("data/h1_test")
    cache.mkdir(parents=True,exist_ok=True)
    pixels={r["parent_id"]:r for r in read("results/h1_audit/pixels.csv")}
    if sha(Path("results/h1_audit/pixels.csv").read_bytes())!=json.loads(Path("configs/11_h1.yaml").read_text(encoding="utf-8-sig"))["pins"]["results/h1_audit/pixels.csv"]:
        raise ValueError("Tile inventory changed")
    records=[]
    for r in guard():
        if r["target"]!="test" or r["split"]!="TEST":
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
    audit=read("results/h1_audit/proposed_counts.csv")
    if len(records)!=460 or len(set(r["rgb"] for r in records))!=460:
        raise ValueError("Duplicate or missing tile")
    for d in targets:
        a=next(r for r in audit if r["domain"]==d and r["split"]=="TEST")
        sub=[r for r in records if r["target"]==d]
        counts=(len({r["parent"] for r in sub}),len({r["group"] for r in sub}),len(sub),sum(r["boxes"] for r in sub))
        if counts!=tuple(int(a[k]) for k in ("parents","groups","tiles","boxes")):
            raise ValueError("Audit mismatch")
        print(d,counts)
    save("tiles.csv",records)

if __name__=="__main__":
    main()
