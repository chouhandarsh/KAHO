"""Held-out handoff. No target optimization, threshold fitting or STREAM access."""
from kaho_tta import (System,Online,check_state,encode_payload,decode_payload,restore,
                      cfg,identity,root,out as tta)
from kaho_source import predict,coco_metrics,load_data,sha,cfg as inference
from kaho_similarity import check_partition
from pathlib import Path
import csv,json,time,io,gc
import numpy as np
import torch

out=Path("results/knowledge_transfer")
options=json.loads(Path("configs/07_transfer.yaml").read_text())


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def timed(fn):
    torch.cuda.synchronize()
    start=time.perf_counter_ns()
    value=fn()
    torch.cuda.synchronize()
    return value,(time.perf_counter_ns()-start)/1e6


def snapshot(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}


def compare(x,y):
    if len(x)!=len(y):
        raise ValueError("Prediction count mismatch")
    result=dict(tiles=len(x),detections=sum(map(len,x)),equal_tiles=0,count_mismatches=0,
                box_max_abs=0.,score_max_abs=0.,class_mismatches=0)
    for a,b in zip(x,y):
        if a.shape!=b.shape:
            result["count_mismatches"]+=1
            continue
        result["equal_tiles"]+=int(np.array_equal(a,b))
        result["class_mismatches"]+=int(np.count_nonzero(a[:,5]!=b[:,5]))
        for k,col in [("box_max_abs",slice(4)),("score_max_abs",4)]:
            result[k]=max(result[k],float(np.abs(a[:,col]-b[:,col]).max(initial=0)))
    return result


def replay(net,seed,ref,x,rows):
    log=read(tta/f"steps_{seed}.csv")
    if len(log)!=len(rows)//4 or [r["parent"] for r in log]!=[rows[4*i]["parent_id"] for i in np.random.default_rng(seed).permutation(len(log))]:
        raise ValueError("Stage 6 order mismatch")
    online=Online(net,ref["stats"],ref["ref"])
    for i in np.random.default_rng(seed).permutation(len(log)):
        step=log.pop(0)
        if step["tiles"].split("|")!=[r["image"] for r in rows[4*i:4*i+4]]:
            raise ValueError("Adaptation tile mismatch")
        observed=online.step(x[4*i:4*i+4].float()/255)
        if any(str(v)!=step[k] for k,v in observed.items()):
            raise ValueError("Adaptation replay mismatch at "+step["parent"])
    return online


def bench(seed,donor,reserve,raw,p):
    def package():
        return encode_payload(donor,p["mean"],p["variance"],p["parents"],seed,p["step"],p["timestamp_ns"])
    def full():
        f=io.BytesIO()
        torch.save(donor.state_dict(),f)
        return f.getvalue()
    records=[]
    for i in range(options["timing_repeats"]+1):
        data,s=timed(package)
        decoded,d=timed(lambda:decode_payload(raw))
        _,r=timed(lambda:restore(reserve,decoded))
        check_state(decode_payload(data)["adapters"],decoded["adapters"],True)
        if len(data)!=len(raw):
            raise ValueError("Re-encoded size mismatch")
        full_data,fs=timed(full)
        full_cpu,fd=timed(lambda:torch.load(io.BytesIO(full_data),map_location="cpu",weights_only=True))
        check_state(donor.state_dict(),full_cpu,True)
        if i:
            records.append(dict(seed=seed,repeat=i,payload_bytes=len(raw),full_bytes=len(full_data),
                          serialize_ms=s,deserialize_ms=d,restore_ms=r,package_total_ms=s+d+r,
                          full_serialize_ms=fs,full_deserialize_ms=fd))
        del full_cpu,full_data
    return records


def run(seed,x,rows,test,truth,ref):
    a,b,c=System(),System(),System()
    systems=[a,b,c]
    ptrs=[{t.data_ptr() for t in m.state_dict().values() if t.numel()} for m in systems]
    if any(ptrs[i]&ptrs[j] for i,j in [(0,1),(0,2),(1,2)]):
        raise ValueError("Shared storage")
    initial=snapshot(a)
    for m in (b,c):
        check_state(initial,m.state_dict(),True)
    replay(b,seed,ref,x,rows)
    check_state(a.base.state_dict(),b.base.state_dict(),True)
    step=options["step"]
    record=next(r for r in json.loads((tta/"summary.json").read_text()) if r["step"]==step and r["seed"]==seed)
    raw=(root/f"adapter_{seed}_{step}.kaho").read_bytes()
    if sha(raw)!=record["sha256"] or step!=len(rows)//4:
        raise ValueError("Wrong donor payload")
    p=decode_payload(raw)
    if (p["seed"],p["step"],p["parents"])!=(seed,step,record["window"]):
        raise ValueError("Payload provenance mismatch")
    check_state(b.adapters.state_dict(),p["adapters"],True)
    print("Replayed donor matches package",seed,flush=True)
    results,preds={},{}
    for name,net in [("A",a),("B",b),("C_before",c),("C_after",c)]:
        if name=="C_after":
            restore(c,p)
            check_state(b.state_dict(),c.state_dict(),True)
        net.requires_grad_(False).eval()
        before=snapshot(net)
        predictions=predict(net,test)
        check_state(before,net.state_dict(),True)
        del before
        preds[name]=predictions
        results[name]=coco_metrics(truth,predictions)
        np.savez_compressed(out/f"{seed}_{name}.npz",*predictions)
        print(seed,name,results[name],flush=True)
    check_state(initial,a.state_dict(),True)
    check_state(dict(b.named_buffers()),dict(c.named_buffers()),True)
    heads=[m.base.model[-1] for m in systems]
    caches={k:torch.equal(getattr(heads[1],k),getattr(heads[2],k)) for k in ("anchors","strides","stride")}
    checks=dict(seed=seed,source_before=compare(preds["A"],preds["C_before"]),
                donor_after=compare(preds["B"],preds["C_after"]),
                source_donor=compare(preds["A"],preds["B"]),cache_equal=caches,
                base_keys=len(a.base.state_dict()),adapter_keys=len(b.adapters.state_dict()),
                buffers=len(dict(b.named_buffers())),missing=[],unexpected=[],independent_storage=True,
                replay_exact=True,evaluation_unchanged=True,payload_sha256=sha(raw))
    print(checks,flush=True)
    (out/f"checks_{seed}.json").write_text(json.dumps(checks,indent=2))
    if not all(caches.values()) or any(checks[k]["equal_tiles"]!=len(test) for k in ("source_before","donor_after")):
        raise ValueError("Non-equivalent predictions or caches")
    diffs={"seed":seed}
    for metric in ("map50","map50_95","precision","recall"):
        av,bv,cv,dv=[r[metric] for r in results.values()]
        diffs.update({metric+"_adapt_pp":100*(bv-av),metric+"_switch_pp":100*(dv-cv),
                      metric+"_abs_switch_pp":100*abs(dv-cv),metric+"_abs_transfer_error_pp":100*abs(bv-dv)})
    return [dict(seed=seed,model=n,**r) for n,r in results.items()],diffs,bench(seed,b,c,raw,p)


def main():
    out.mkdir(parents=True,exist_ok=True)
    if (out/"summary.json").exists():
        raise FileExistsError("Preserve existing results in a separate directory")
    parents=read(Path("results/transfer/splits/parents.csv"))
    for row in parents:
        for k in ("west","east","north","south"):
            row[k]=float(row[k])
    check_partition(parents)
    ref=torch.load(root/"source_stats.pt",map_location="cuda",weights_only=True)
    x,labels,rows=load_data("ADAPT")
    test,truth,trows=load_data("TEST")
    if (ref["identity"]!=identity or labels or len(x)!=4*options["adapt_parents"] or
        len(test)!=options["test_tiles"] or sum(map(len,truth))!=options["test_boxes"] or
        len(set(r["parent_id"] for r in trows))!=options["test_parents"]):
        raise ValueError("Unexpected inputs")
    for role,items in [("ADAPT",rows),("TEST",trows)]:
        if {r["parent_id"] for r in items}!={r["parent_id"] for r in parents if r["role"]==role}:
            raise ValueError("Parent role mismatch")
    write("test_order.csv",trows)
    metrics,deltas,times=[],[],[]
    for seed in cfg["seeds"]:
        records,delta,benchmarks=run(seed,x,rows,test,truth,ref)
        metrics.extend(records)
        deltas.append(delta)
        times.extend(benchmarks)
        write("results.csv",metrics)
        write("differences.csv",deltas)
        write("timing.csv",times)
        gc.collect()
    sizes={k:times[0][k] for k in ("payload_bytes","full_bytes")}
    if any(t[k]!=v for k,v in sizes.items() for t in times):
        raise ValueError("Variable size")
    write("estimated_network.csv",[dict(mbps=rate,**{k.replace("_bytes","_ms"):v*8/(1000*rate)
          for k,v in sizes.items()}) for rate in options["link_mbps"]])
    summary=dict(sizes=sizes,median_ms={k:float(np.median([t[k] for t in times])) for k in times[0] if k.endswith("_ms")},
        means={m:{k:float(np.mean([r[k] for r in metrics if r["model"]==m])) for k in ("map50","map50_95","precision","recall")}
               for m in ("A","B","C_before","C_after")},
        mean_pp={k:float(np.mean([d[k] for d in deltas])) for k in deltas[0] if k!="seed"},
        inference=inference,options=options,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        deterministic=torch.are_deterministic_algorithms_enabled())
    print(summary)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
