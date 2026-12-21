"""Matched prequential replacement on STREAM. Score only after all predictions are sealed."""
from kaho_tta import System,Online,check_state,decode_payload,restore,cfg,root,identity,out as tta
from kaho_source import predict_online,coco_metrics,load_data,sha,cfg as inference
from kaho_similarity import check_partition
from pathlib import Path
import csv,json,gc,importlib,sys
import numpy as np
import torch

prior=importlib.import_module("07_transfer")
out=Path("results/replacement")
settings=json.loads(Path("configs/08_stream.yaml").read_text())
arms=("conventional","kaho","uninterrupted")
seeds=cfg["seeds"]


def save(name,data):
    with (out/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def batches(rows):
    ids=list(dict.fromkeys(r["parent_id"] for r in rows))
    if len(ids)!=settings["parents"] or len(rows)!=settings["tiles"] or settings["order"]!="manifest":
        raise ValueError("Invalid stream size or order")
    chunks=[]
    for p in ids:
        indices=[i for i,r in enumerate(rows) if r["parent_id"]==p]
        if indices!=list(range(indices[0],indices[-1]+1)) or len({rows[i]["quadrant"] for i in indices})!=len(indices):
            raise ValueError("Parent split or repeated tile")
        chunks.append((p,indices[0],indices[-1]+1))
    return chunks


def start(seed,ref,x,rows):
    nets={k:System() for k in arms}
    a,c,b=nets.values()
    ptrs=[{t.data_ptr() for t in n.state_dict().values() if t.numel()} for n in nets.values()]
    if any(ptrs[i]&ptrs[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError("Shared storage")
    for n in (b,c):
        check_state(a.state_dict(),n.state_dict(),True)
    continuing=prior.replay(b,seed,ref,x,rows)
    step=settings["donor_step"]
    raw=(root/f"adapter_{seed}_{step}.kaho").read_bytes()
    record=next(r for r in json.loads((tta/"summary.json").read_text()) if r["seed"]==seed and r["step"]==step)
    p=decode_payload(raw)
    if sha(raw)!=record["sha256"] or (p["seed"],p["step"],p["parents"])!=(seed,step,record["window"]):
        raise ValueError("Incorrect payload")
    restore(c,p)
    check_state(b.state_dict(),c.state_dict(),True)
    check_state(a.base.state_dict(),b.base.state_dict(),True)
    states={k:Online(nets[k],ref["stats"],ref["ref"]) for k in arms[:2]}
    for state in states.values():
        if state.ema or state.opt.state:
            raise ValueError("Stale optimizer")
        check_state({k:v["mean"] for k,v in ref["stats"].items()},state.means,True)
    if not continuing.opt.state or not continuing.ema:
        raise ValueError("Lost donor history")
    states[arms[2]]=continuing
    return states


def stream(seed,states,images,chunks):
    results={k:[] for k in arms}
    logs=[]
    frozen={k:v.cpu().clone() for k,v in states[arms[0]].net.base.state_dict().items()}
    for t,(parent,lo,hi) in enumerate(chunks,1):
        x=images[lo:hi]
        predictions={}
        for arm,s in states.items():
            before=prior.snapshot(s.net.adapters)
            predictions[arm]=predict_online(s.net,x)
            check_state(before,s.net.adapters.state_dict(),True)
            if len(predictions[arm])!=hi-lo:
                raise ValueError("Incomplete predictions")
            results[arm].extend(predictions[arm])
        eq=prior.compare(predictions["kaho"],predictions["uninterrupted"])["equal_tiles"]
        if t==1 and eq!=hi-lo:
            raise ValueError("Immediate handoff differs")
        for arm,s in states.items():
            info=s.step(x.float()/255)
            logs.append(dict(seed=seed,arm=arm,step=t,parent=parent,tiles=hi-lo,
                             kaho_vs_uninterrupted_equal_tiles=eq,**info))
        print(seed,t,parent,hi-lo,"tiles,",eq,"identical KAHO/uninterrupted",flush=True)
    for arm,s in states.items():
        check_state(frozen,s.net.base.state_dict(),True)
        np.savez_compressed(out/f"{seed}_{arm}.npz",*results[arm])
    return logs


def score(truth,rows):
    chunks=batches(rows)
    if sum(map(len,truth))!=settings["boxes"]:
        raise ValueError("Wrong stream targets")
    windows,curve,individual=[],[],[]
    for seed in seeds:
        for arm in arms:
            with np.load(out/f"{seed}_{arm}.npz") as data:
                preds=[data[f"arr_{i}"] for i in range(len(rows))]
            def evaluate(start,end):
                lo,hi=chunks[start-1][1],chunks[end-1][2]
                return dict(seed=seed,arm=arm,start=start,end=end,tiles=hi-lo,boxes=sum(map(len,truth[lo:hi])),
                            **coco_metrics(truth[lo:hi],preds[lo:hi]))
            for t,(parent,lo,hi) in enumerate(chunks,1):
                curve.append(evaluate(1,t))
                individual.append(dict(parent=parent,**evaluate(t,t)))
            for key,(start,end) in settings["windows"].items():
                windows.append(dict(window=key,**evaluate(start,end)))
    save("results.csv",windows)
    save("cumulative.csv",curve)
    save("parents.csv",individual)
    means=[]
    metrics=("map50","map50_95","precision","recall","tp","detections")
    for key in settings["windows"]:
        for arm in arms:
            subset=[r for r in windows if r["window"]==key and r["arm"]==arm]
            means.append(dict(window=key,arm=arm,boxes=subset[0]["boxes"],
                              **{k:float(np.mean([r[k] for r in subset])) for k in metrics}))
    save("means.csv",means)
    diffs=[]
    for key in settings["windows"]:
        for seed in seeds:
            group={r["arm"]:r for r in windows if r["window"]==key and r["seed"]==seed}
            for arm in ("conventional","uninterrupted"):
                diffs.append(dict(seed=seed,window=key,comparison="kaho_minus_"+arm,
                                  **{k+"_pp":100*(group["kaho"][k]-group[arm][k]) for k in metrics[:4]}))
    save("differences.csv",diffs)
    return means


def main():
    out.mkdir(parents=True,exist_ok=True)
    if (out/"summary.json").exists() and "--rescore" not in sys.argv:
        raise FileExistsError("Preserve the completed run first")
    parents=prior.read(Path("results/transfer/splits/parents.csv"))
    for row in parents:
        for k in ("west","east","north","south"):
            row[k]=float(row[k])
    check_partition(parents)
    images,truth,rows=load_data("STREAM")
    chunks=batches(rows)
    if {p for p,_,_ in chunks}!={r["parent_id"] for r in parents if r["role"]=="STREAM"}:
        raise ValueError("Stream mismatch")
    if "--rescore" in sys.argv:
        score(truth,rows)
        return
    save("order.csv",rows)
    x,labels,adapt=load_data("ADAPT")
    ref=torch.load(root/"source_stats.pt",map_location="cuda",weights_only=True)
    if labels or ref["identity"]!=identity or len(x)!=4*settings["donor_step"]:
        raise ValueError("Wrong donor data")
    logs=[]
    for seed in seeds:
        states=start(seed,ref,x,adapt)
        logs.extend(stream(seed,states,images,chunks))
        save("updates.csv",logs)
        del states
        gc.collect()
    summary=dict(seeds=seeds,settings=settings,inference=inference,gpu=torch.cuda.get_device_name(),
                 deterministic=torch.are_deterministic_algorithms_enabled(),
                 updates={k:sum(r["updated"] for r in logs if r["arm"]==k) for k in arms},
                 means=score(truth,rows))
    print(summary,flush=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
