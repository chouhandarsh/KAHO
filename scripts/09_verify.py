"""Rescore archived predictions without retraining or modifying experiment outputs."""
from pathlib import Path
import csv,json
import numpy as np
from kaho_source import sha,coco_metrics,cfg,weights
from kaho_tta import decode_payload,root
from kaho_similarity import check_partition
R=Path("results")
dst=R/"report"
dst.mkdir(exist_ok=True)
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))
def require(ok,detail):
    if not ok:
        raise ValueError(detail)
def verify(r,labels,outputs):
    m=coco_metrics(labels,outputs)
    for k,v in m.items():
        np.testing.assert_allclose(float(r[k]),v,rtol=0,atol=1e-12)
    return m

parents=read(R/"transfer/splits/parents.csv")
for p in parents:
    for k in ("west","south","east","north"):
        p[k]=float(p[k])
check_partition(parents)
manifest=R/"transfer/splits/tiles.csv"
require(sha(manifest.read_bytes())==cfg["tiles_sha256"],"Tile manifest")
tiles=read(manifest)
info=json.loads((R/"source_training/verified.json").read_text())
require(sha(weights.read_bytes())==info["sha256"],"Source digest")
for rec in read(R/"continual_tta/checkpoints.csv"):
    raw=(root/("adapter_"+rec["seed"]+"_"+rec["step"]+".kaho")).read_bytes()
    require(sha(raw)==rec["sha256"],"Payload digest")
    p=decode_payload(raw)
    require(len(p["adapters"])==12 and str(p["step"])==rec["step"] and str(p["seed"])==rec["seed"],"Payload metadata")
counts={}
matched=0
for split,folder in [("SOURCE_VAL","source_training"),("TEST","knowledge_transfer"),("STREAM","replacement")]:
    base=R/folder
    rows=[r for r in tiles if r["role"]==split]
    labels=[]
    for r in rows:
        data=Path(r["label"]).read_bytes()
        require(sha(data)==r["label_sha256"],"Label hash")
        labels.append(np.array(data.split(),dtype=np.float32).reshape(-1,5))
    def predictions(name):
        with np.load(base/(name+".npz")) as f:
            require(len(f.files)==len(rows),name)
            return [f[f"arr_{i}"] for i in range(len(rows))]
    if split=="SOURCE_VAL":
        verify(info["building"],labels,predictions("best_predictions"))
        counts[split]=1
    else:
        require(rows==read(base/("test_order.csv" if split=="TEST" else "order.csv")),"Order")
        records=read(base/"results.csv")
        ids=list(dict.fromkeys(r["parent_id"] for r in rows))
        for r in records:
            key=r["seed"]+"_"+r.get("model",r.get("arm",""))
            pred=predictions(key)
            if split=="STREAM":
                indices=[i for i,t in enumerate(rows) if int(r["start"])<=ids.index(t["parent_id"])+1<=int(r["end"])]
                verify(r,[labels[i] for i in indices],[pred[i] for i in indices])
            else:
                verify(r,labels,pred)
                if r["model"] in ("A","B"):
                    for x,y in zip(pred,predictions(r["seed"]+("_C_after" if r["model"]=="B" else "_C_before"))):
                        np.testing.assert_array_equal(x,y,strict=True)
                        if r["model"]=="B":
                            matched+=len(x)
        counts[split]=len(records)
    print(split,counts[split],"score rows reproduced",flush=True)
require(counts==dict(SOURCE_VAL=1,TEST=12,STREAM=54) and matched==7813,"Coverage")
result=dict(rows_rescored=counts,matched_donor_detections=matched,source_sha256=info["sha256"],
            verified_payloads=9,manifest_sha256=cfg["tiles_sha256"])
(dst/"audit.json").write_text(json.dumps(result,indent=2))
