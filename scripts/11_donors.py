"""Stage 11. Unlabeled H1 donor acquisition and verified payload export."""
from kaho_tta import (System,Online,check_state,identity,decode_payload,encode_payload,
                      restore,cfg,sha)
from kaho_similarity import describe,check_partition
import importlib,json,csv,time
from pathlib import Path
import numpy as np
import torch

out=Path("results/h1")
ck=Path("checkpoints/h1")
settings=json.loads(Path("configs/11_h1.yaml").read_text(encoding="utf-8-sig"))
tile_input=importlib.import_module("03_similarity").tile_input


def read(p):
    with open(p,encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(name,records):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def lock():
    for path,digest in settings["pins"].items():
        if sha(Path(path).read_bytes())!=digest:
            raise ValueError("Input changed "+path)
    data=Path("results/h1_audit/proposed_parents.csv").read_bytes()
    path=out/"locked_parents.csv"
    if path.exists() and path.read_bytes()!=data:
        raise ValueError("Locked split mismatch")
    rows=read("results/h1_audit/proposed_parents.csv")
    lookup={r["parent_id"]:r for r in read("audit/xbd/parents.csv")}
    pixels={r["parent_id"]:r for r in read("results/h1_audit/pixels.csv")}
    prior={r["parent_id"]:r["role"] for r in read("results/transfer/splits/parents.csv")}
    if len(rows)!=455 or len({r["parent_id"] for r in rows})!=455:
        raise ValueError("Bad manifest")
    for r in rows:
        pid=r["parent_id"]
        if pid in prior or any(r[k]!=lookup[pid][k] for k in ("event","post_catalog","post_rgb_sha256")):
            raise ValueError("Prior exposure or conflicting inventory")
        lookup[pid]["role"]=r["domain"]+"/"+r["split"]
    seen={}
    for pid,r in lookup.items():
        r.setdefault("role","prior/"+prior.get(pid,"reserved"))
        for k in ("west","south","east","north"):
            r[k]=float(r[k])
        for j in range(4):
            digest=pixels[pid]["tile"+str(j)]
            if digest!="blank" and seen.setdefault(digest,r["role"])!=r["role"]:
                raise ValueError("Tile leakage "+pid)
    check_partition(list(lookup.values()))
    if not path.exists():
        path.write_bytes(data)
    print("Locked",sha(data),"parents",len(rows),flush=True)
    return rows,lookup,pixels


def export(net,receiver,initial,domain,seed,step,used,features):
    names=used[-cfg["window"]:]
    if len(names)<cfg["min_samples"]:
        raise ValueError("Insufficient contributing parents")
    mu,var=map(torch.from_numpy,describe([features[n] for n in names]))
    path=ck/f"{domain}_{seed}_{step}.kaho"
    stamp=time.time_ns()
    path.write_bytes(encode_payload(net,mu,var,names,seed,step,stamp))
    data=path.read_bytes()
    p=decode_payload(data)
    if (p["parents"],p["seed"],p["step"],p["timestamp_ns"])!=(names,seed,step,stamp):
        raise ValueError("Metadata mismatch")
    if not torch.equal(p["mean"],mu) or not torch.equal(p["variance"],var):
        raise ValueError("Metadata tensor mismatch")
    restore(receiver,p)
    check_state(net.adapters.state_dict(),receiver.adapters.state_dict(),True)
    delta=torch.cat([(v-initial[k]).flatten() for k,v in p["adapters"].items()])
    if not delta.count_nonzero():
        raise ValueError("No change")
    return dict(domain=domain,seed=seed,step=step,updates=len(used),changed=int(delta.count_nonzero()),
                delta_l2=float(delta.norm()),payload=path.as_posix(),bytes=len(data),sha256=sha(data),
                contributors="|".join(names),exact_restore=True)


def main():
    out.mkdir(exist_ok=True,parents=True)
    ck.mkdir(exist_ok=True,parents=True)
    if (out/"donors.json").exists():
        raise FileExistsError("Archive completed run before repeating")
    rows,lookup,pixels=lock()
    net,receiver=System(),System()
    check_state(net.state_dict(),receiver.state_dict(),True)
    ref=torch.load("checkpoints/tta/source_stats.pt",map_location="cuda",weights_only=True)
    if ref["identity"]!=identity:
        raise ValueError("Incompatible source statistics")
    initial={k:v.cpu().clone() for k,v in net.adapters.state_dict().items()}
    frozen={k:v.clone() for k,v in net.base.state_dict().items()}
    domains=sorted({r["domain"] for r in rows})
    steps,packages,features=[],[],{}
    for domain in domains:
        net.bypass=True
        images={}
        for role in ("ADAPT","DESC_B"):
            ids=[r["parent_id"] for r in rows if r["domain"]==domain and r["split"]==role]
            if len(ids)!=8:
                raise ValueError("Expected eight originals per role")
            for pid in ids:
                tiles=tile_input(lookup[pid])
                for j,tile in enumerate(tiles):
                    if sha(tile.transpose(1,2,0).tobytes())!=pixels[pid]["tile"+str(j)]:
                        raise ValueError("Changed or blank quadrant "+pid)
                x=torch.from_numpy(tiles).contiguous().cuda().float()/255
                with torch.no_grad():
                    net(x)
                    z=torch.cat([net.features[str(k)].mean((2,3)) for k in cfg["layers"]],1).mean(0)
                    features[pid]=z.cpu().numpy()
                if role=="ADAPT":
                    images[pid]=x
        net.features.clear()
        net.bypass=False
        for seed in cfg["seeds"]:
            net.adapters.load_state_dict(initial,strict=True)
            check_state(initial,net.adapters.state_dict(),True)
            state=Online(net,ref["stats"],ref["ref"])
            used=[]
            for step,pid in enumerate(np.random.default_rng(seed).permutation(list(images)).tolist(),1):
                obs=state.step(images[pid])
                steps.append(dict(domain=domain,seed=seed,step=step,parent=pid,image=lookup[pid]["post_image"],**obs))
                if obs["updated"]:
                    used.append(pid)
                if step in settings["save_steps"]:
                    packages.append(export(net,receiver,initial,domain,seed,step,used,features))
            check_state(frozen,net.base.state_dict(),True)
            check_state(frozen,receiver.base.state_dict(),True)
            print(domain,seed,len(used),"updates","delta",packages[-1]["delta_l2"],flush=True)
        write("updates.csv",steps)
        write("checkpoints.csv",packages)
    np.savez_compressed(out/"h0.npz",ids=list(features),features=np.stack(list(features.values())))
    summary=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),identity=identity,
                 deterministic=torch.are_deterministic_algorithms_enabled(),domains=domains,
                 steps=len(steps),updates=sum(r["updated"] for r in steps),
                 clipped=sum(r["grad_norm"]>cfg["clip"] for r in steps),
                 objects=sum(r["objects"] for r in steps),empty_steps=sum(r["objects"]==0 for r in steps),
                 frozen_entries=len(frozen),adapter_entries=len(initial),packages=len(packages),vectors=len(features))
    print(summary)
    (out/"donors.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
