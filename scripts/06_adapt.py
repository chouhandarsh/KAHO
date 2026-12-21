"""Continual donor runs. No TEST, STREAM, VAL or DESC_B access."""
from kaho_tta import (cfg,root,out,identity,System,Online,check_state,encode_payload,decode_payload,restore)
from kaho_source import load_data,sha
from kaho_similarity import describe
import torch,numpy as np
import csv,json,time


def main():
    if (out/"summary.json").exists():
        raise FileExistsError("Archive previous TTA run first")
    ref = torch.load(root/"source_stats.pt",map_location="cuda",weights_only=True)
    if ref["identity"]!=identity:
        raise ValueError("Stale source statistics")
    x,labels,rows = load_data("ADAPT")
    with np.load(out/"adapt_h0.npz") as cache:
        ids = cache["ids"].tolist()
        features = cache["features"]
    if labels or len(x)!=96 or [r["parent_id"] for r in rows]!=[i for i in ids for _ in range(4)]:
        raise ValueError("Adaptation manifest mismatch")
    reserve = System()
    frozen = {k:v.cpu().clone() for k,v in reserve.base.state_dict().items()}
    initial = {k:v.cpu().clone() for k,v in reserve.adapters.state_dict().items()}
    results = []
    for seed in cfg["seeds"]:
        net = System()
        check_state(initial,net.adapters.state_dict(),True)
        online = Online(net,ref["stats"],ref["ref"])
        history,used = [],[]
        with (out/f"steps_{seed}.csv").open("w",newline="") as f:
            for step,i in enumerate(np.random.default_rng(seed).permutation(len(ids)),1):
                r = online.step(x[4*i:4*i+4].float()/255)
                r.update(seed=seed,step=step,parent=ids[i],tiles="|".join(s["image"] for s in rows[4*i:4*i+4]))
                if step==1:
                    writer = csv.DictWriter(f,fieldnames=list(r))
                    writer.writeheader()
                writer.writerow(r)
                f.flush()
                history.append(r)
                if r["updated"]:
                    used.append(i)
                if step not in cfg["checkpoints"]:
                    continue
                if len(used)<cfg["min_samples"]:
                    raise ValueError("Insufficient updates for a new signature")
                check_state(frozen,net.base.state_dict(),True)
                window = used[-cfg["window"]:]
                mu,var = map(torch.from_numpy,describe(features[window]))
                names = [ids[j] for j in window]
                stamp = time.time_ns()
                data = encode_payload(net,mu,var,names,seed,step,stamp)
                file = root/f"adapter_{seed}_{step}.kaho"
                file.write_bytes(data)
                p = decode_payload(file.read_bytes())
                if (p["parents"],p["timestamp_ns"],p["seed"],p["step"])!=(names,stamp,seed,step):
                    raise ValueError("Metadata mismatch")
                if not torch.equal(p["mean"],mu) or not torch.equal(p["variance"],var):
                    raise ValueError("Descriptor mismatch")
                restore(reserve,p)
                check_state(frozen,reserve.base.state_dict(),True)
                check_state(net.state_dict(),reserve.state_dict(),True)
                delta = torch.cat([(v-initial[k]).flatten() for k,v in p["adapters"].items()])
                if not delta.count_nonzero():
                    raise ValueError("No adapter change")
                summary = dict(seed=seed,step=step,updates=len(used),stat_hits=sum(t["stat"] for t in history),
                               moving_hits=sum(t["moving"] for t in history),objects=sum(t["objects"] for t in history),
                               empty_steps=sum(t["objects"]==0 for t in history),final_image_loss=r["image_loss"],
                               weighted_obj_fraction=sum(t["object_loss"] for t in history)*1e-4/sum(t["image_loss"] for t in history),
                               changed=int(delta.count_nonzero()),parameters=delta.numel(),delta_norm=delta.norm().item(),
                               bytes=len(data),sha256=sha(data),adapter_keys=len(initial),base_keys=len(frozen),
                               exact_state=True,window=names)
                results.append(summary)
                print({k:v for k,v in summary.items() if k not in ("window","sha256")},flush=True)
        del online,net
    with (out/"checkpoints.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    (out/"summary.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
