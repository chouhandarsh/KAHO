"""Replay xBD metadata/geotransform checks and hash all post quadrants before H1."""
import csv,hashlib,json,importlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

out=Path("results/h1_audit")
out.mkdir(parents=True,exist_ok=True)
inventory=importlib.import_module("02_inventory")
geo=json.loads(Path("data/raw/xbd/xview_geotransforms.json").read_bytes())


def inspect(r):
    parent=r["parent_id"]
    labels,images={},{}
    for phase in ("pre","post"):
        p=inventory.ROOT/r[phase+"_image"]
        doc=json.loads((p.parent.parent/"labels"/(p.stem+".json")).read_bytes())
        if doc["metadata"]["img_name"]!=p.name or p.stem!=parent+"_"+phase+"_disaster":
            raise ValueError("Mispaired annotation "+parent)
        images[parent,phase]=p
        labels[parent,phase]=doc["metadata"]
    new=inventory.inspect_pair(parent,labels,images,geo)
    if {k:str(v) for k,v in new.items()}!=r:
        raise ValueError("Prior inventory mismatch "+parent)
    record=dict(parent_id=parent,sensor=doc["metadata"]["sensor"])
    with Image.open(images[parent,"post"]) as im:
        rgb=im.convert("RGB")
    for i in range(4):
        x,y=i%2*512,i//2*512
        tile=rgb.crop((x,y,x+512,y+512))
        record["tile"+str(i)]=hashlib.sha256(tile.tobytes()).hexdigest() if tile.getbbox() else "blank"
    return record


if __name__=="__main__":
    with open("audit/xbd/parents.csv") as f:
        rows=list(csv.DictReader(f))
    with ThreadPoolExecutor(max_workers=4) as pool,(out/"pixels.tmp").open("w",newline="") as f:
        for n,result in enumerate(pool.map(inspect,rows),1):
            if n==1:
                w=csv.DictWriter(f,fieldnames=list(result))
                w.writeheader()
            w.writerow(result)
            if n%100==0:
                print("Reverified",n,flush=True)
    if n!=933:
        raise ValueError("Incomplete input")
    (out/"pixels.tmp").replace(out/"pixels.csv")
    print("Reverified",n,"pairs")
