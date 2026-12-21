"""Frozen source, own and external inference. Only validation grids are eligible."""
from kaho_tta import System,restore,decode_payload,check_state,cfg,sha
from kaho_source import predict,coco_metrics
from kaho_similarity import describe,symmetric_kl,compatibility
import importlib,json
from pathlib import Path
import torch,numpy as np

prep=importlib.import_module("12_prepare")
out,conf=prep.out,prep.conf


def main():
    if (out/"evaluated.json").exists():
        raise FileExistsError("Archive the validation run first")
    manifest=prep.guard()
    tiles=prep.read(out/"tiles.csv")
    targets=conf["targets"]
    if len(tiles)!=190 or {r["target"] for r in tiles}!=set(targets):
        raise ValueError("Bad validation tile list")
    h0_ids={r["parent_id"] for r in manifest if r["split"] in ("ADAPT","DESC_B")}
    with np.load("results/h1/h0.npz") as f:
        mask=np.isin(f["ids"],list(h0_ids))
        feats=dict(zip(f["ids"][mask],f["features"][mask]))
    if set(feats)!=h0_ids:
        raise ValueError("Missing validation features")
    np.savez(out/"validation_features.npz",ids=list(feats),features=np.stack(list(feats.values())))
    packages={(r["domain"],int(r["seed"]),int(r["step"])):r for r in prep.read("results/h1/checkpoints.csv") if r["domain"] in targets}
    source=System().requires_grad_(False)
    net=System().requires_grad_(False)
    check_state(source.state_dict(),net.state_dict(),True)
    results=[]
    def score(model,key):
        before={k:v.clone() for k,v in model.state_dict().items()}
        preds=predict(model,images)
        check_state(before,model.state_dict(),True)
        check_state(source.base.state_dict(),model.base.state_dict(),True)
        np.savez_compressed(out/(key+".npz"),*preds)
        return coco_metrics(labels,preds)
    for target in targets:
        rows=[r for r in tiles if r["target"]==target]
        valid={r["parent_id"] for r in manifest if r["domain"]==target and r["split"]=="VAL"}
        if {r["parent"] for r in rows}!=valid or len(set(r["rgb"] for r in rows))!=len(rows):
            raise ValueError("Invalid VAL coverage")
        x,labels=[],[]
        for r in rows:
            loc=Path("data/h1_validation")/(r["parent"]+"_"+r["quadrant"]+".npz")
            if loc.as_posix()!=r["file"]:
                raise ValueError("Unexpected path")
            with np.load(loc) as data:
                im,truth=data["image"],data["truth"]
            if sha(im.tobytes())!=r["rgb"] or sha(truth.tobytes())!=r["labels_sha"]:
                raise ValueError("Data changed")
            x.append(torch.from_numpy(im).permute(2,0,1))
            labels.append(truth)
        images=torch.stack(x).cuda()
        desc=describe([feats[r["parent_id"]] for r in manifest if r["domain"]==target and r["split"]=="DESC_B"])
        baseline=score(source,target+"_source")
        print(target,"source",baseline,flush=True)
        for step in [conf["primary_step"],*conf["diagnostic_steps"]]:
            for seed in cfg["seeds"]:
                record=dict(target=target,donor=next(d for d in targets if d!=target),step=step,seed=seed)
                record.update({"source_"+k:v for k,v in baseline.items()})
                for role,d in [("own",target),("donor",record["donor"])]:
                    meta=packages[d,seed,step]
                    path=Path("checkpoints/h1")/f"{d}_{seed}_{step}.kaho"
                    raw=path.read_bytes()
                    if sha(raw)!=meta["sha256"]:
                        raise ValueError("Digest mismatch")
                    p=decode_payload(raw)
                    allowed={r["parent_id"] for r in manifest if r["domain"]==d and r["split"]=="ADAPT"}
                    if not set(p["parents"])<=allowed or (seed,step)!=(p["seed"],p["step"]):
                        raise ValueError("Donor mismatch")
                    donor=describe([feats[i] for i in p["parents"]])
                    for a,b in zip(donor,[p["mean"],p["variance"]]):
                        np.testing.assert_array_equal(a,b.numpy())
                    dist=symmetric_kl(donor,desc,conf["epsilon"])
                    record[role+"_D"]=dist
                    record[role+"_K"]=compatibility(dist,conf["tau"])
                    restore(net,p)
                    metrics=score(net,f"{target}_{role}_{step}_{seed}")
                    record.update({role+"_"+k:v for k,v in metrics.items()})
                record["delta_K"]=record["donor_K"]-record["own_K"]
                for k in ("map50","map50_95","precision","recall"):
                    for ref in ("source","own"):
                        record[k+"_vs_"+ref+"_pp"]=100*(record["donor_"+k]-record[ref+"_"+k])
                results.append(record)
                prep.write("all_steps.csv",results)
                print(target,step,seed,"donor AP50-95",record["donor_map50_95"],"gain pp",record["map50_95_vs_source_pp"],"switch pp",record["map50_95_vs_own_pp"],flush=True)
    prep.write("results.csv",[r for r in results if r["step"]==conf["primary_step"]])
    (out/"evaluated.json").write_text(json.dumps(dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
        deterministic=torch.are_deterministic_algorithms_enabled(),evaluations=2+2*len(results),targets=targets),indent=2))


if __name__=="__main__":
    main()
