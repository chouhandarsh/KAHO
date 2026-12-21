"""Paired spatial cluster and order-seed bootstrap of held-out building AP."""
from kaho_source import coco_metrics,sha
from kaho_tta import cfg
from pathlib import Path
import csv,json
import numpy as np

out=Path("results/knowledge_transfer")
settings=json.loads(Path("configs/07_transfer.yaml").read_text())


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def cached_matches(truth,preds):
    matches=coco_metrics(truth,preds,return_matches=True)
    scores,correct,tiles=[],[],[]
    for i,e in enumerate(matches):
        if e is None:
            continue
        if np.any(e["dtIgnore"]) or np.any(e["gtIgnore"]):
            raise ValueError("Only supports all-area matches without ignored annotations")
        scores.extend(e["dtScores"])
        correct.extend(e["dtMatches"].T>0)
        tiles.extend([i]*len(e["dtScores"]))
    order=np.argsort(-np.array(scores),kind="stable")
    return np.array(tiles)[order],np.array(correct).T[:,order]


def ap(cache,weights,n):
    tile,correct=cache
    hits=np.repeat(correct,weights[tile],axis=1)
    tp=hits.cumsum(axis=1)
    precision=tp/(np.arange(hits.shape[1])+1)
    interp=np.maximum.accumulate(precision[:,::-1],axis=1)[:,::-1]
    recall=tp/n
    levels=np.linspace(0,1,101)
    inds=np.stack([np.searchsorted(r,levels) for r in recall])
    values=np.take_along_axis(np.pad(interp,((0,0),(0,1))),inds,axis=1).mean(axis=1)
    return np.array([values[0],values.mean()])


def main():
    rows=read(out/"test_order.csv")
    groups={r["parent_id"]:r["group"] for r in read(Path("results/transfer/splits/parents.csv")) if r["role"]=="TEST"}
    names,tile_groups=np.unique([groups[r["parent_id"]] for r in rows],return_inverse=True)
    truth=[]
    for r in rows:
        data=Path(r["label"]).read_bytes()
        if sha(data)!=r["label_sha256"]:
            raise ValueError("Label changed")
        truth.append(np.array(data.split(),dtype=np.float32).reshape(-1,5))
    counts=np.array(list(map(len,truth)))
    cache={}
    records=read(out/"results.csv")
    if len(records)!=4*len(cfg["seeds"]):
        raise ValueError("Incomplete run")
    for row in records:
        with np.load(out/(row["seed"]+"_"+row["model"]+".npz")) as archive:
            preds=[archive[f"arr_{i}"] for i in range(len(rows))]
        metrics=coco_metrics(truth,preds)
        for key,v in metrics.items():
            np.testing.assert_allclose(v,float(row[key]),rtol=0,atol=1e-12)
        data=cached_matches(truth,preds)
        np.testing.assert_allclose(ap(data,np.ones_like(counts),counts.sum()),
                                   [metrics["map50"],metrics["map50_95"]],rtol=0,atol=1e-12)
        cache[int(row["seed"]),row["model"]]=data
    rng=np.random.default_rng(settings["bootstrap_seed"])
    seeds=cfg["seeds"]
    draws=[]
    for i in range(settings["bootstrap_reps"]):
        w=np.bincount(rng.integers(len(names),size=len(names)),minlength=len(names))[tile_groups]
        n=w@counts
        if n==0:
            raise ValueError("Resample without boxes")
        sampled=rng.choice(seeds,size=len(seeds))
        if i==0:
            # Independent COCO recomputation for a nontrivial duplicated sample.
            indices=np.repeat(np.arange(len(w)),w)
            with np.load(out/f"{seeds[0]}_B.npz") as f:
                m=coco_metrics([truth[j] for j in indices],[f[f"arr_{j}"] for j in indices])
            np.testing.assert_allclose(ap(cache[seeds[0],"B"],w,n),[m["map50"],m["map50_95"]],atol=1e-12,rtol=0)
        diffs={s:ap(cache[s,"B"],w,n)-ap(cache[s,"A"],w,n) for s in set(sampled)}
        draws.append(100*np.mean([diffs[s] for s in sampled],axis=0))
    result=dict(spatial_groups=len(names),reps=len(draws),seeds=seeds,
                percentile_95_pp=dict(zip(["map50","map50_95"],np.percentile(draws,[2.5,97.5],axis=0).T.tolist())))
    np.savetxt(out/"bootstrap.csv",draws,delimiter=",",header="map50_gain_pp,map50_95_gain_pp",comments="")
    (out/"bootstrap.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
