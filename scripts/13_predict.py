"""Strict, deterministic held-out inference with no updates."""
from kaho_tta import System,restore,decode_payload,check_state,cfg
from kaho_source import predict
from kaho_similarity import describe
from h1_test import *
import numpy as np,torch,time

def main():
    manifest=guard()
    folder=out/"predictions"
    folder.mkdir(exist_ok=True)
    if (out/"inference.json").exists():
        raise FileExistsError("Archive the prior inference run")
    source=System().requires_grad_(False)
    net=System().requires_grad_(False)
    check_state(source.state_dict(),net.state_dict(),True)
    if not torch.are_deterministic_algorithms_enabled():
        raise ValueError("Determinism disabled")
    with np.load("results/h1/h0.npz") as z:
        features=dict(zip(z["ids"].tolist(),z["features"]))
    packages={}
    for r in read("results/h1/checkpoints.csv"):
        if int(r["step"])!=conf["step"]:
            continue
        d,s=r["domain"],int(r["seed"])
        raw=Path(r["payload"]).read_bytes()
        if sha(raw)!=r["sha256"]:
            raise ValueError("Package hash")
        p=decode_payload(raw)
        ids=[a["parent_id"] for a in manifest if a["domain"]==d and a["split"]=="ADAPT"]
        if (s,p["step"],p["parents"])!=(p["seed"],8,np.random.default_rng(s).permutation(ids).tolist()):
            raise ValueError("Donor mismatch")
        for a,b in zip(describe([features[i] for i in p["parents"]]),[p["mean"],p["variance"]]):
            np.testing.assert_array_equal(a,b.numpy())
        packages[d,s]=p
    if len(packages)!=24:
        raise ValueError("Payload count")
    print("Verified 24 step-8 packages",flush=True)
    logs=[]
    for t in targets:
        rows=tiles(t)
        valid={a["parent_id"] for a in manifest if a["domain"]==t and a["split"]=="TEST"}
        if {r["parent"] for r in rows}!=valid:
            raise ValueError("Target mismatch")
        images=torch.empty((len(rows),3,512,512),dtype=torch.uint8,device="cuda")
        for j,r in enumerate(rows):
            with np.load(r["file"]) as f:
                im=f["image"]
            if sha(im.tobytes())!=r["rgb"]:
                raise ValueError("Changed input")
            images[j].copy_(torch.from_numpy(im).permute(2,0,1))
        for i,(d,s) in enumerate(arms()):
            model=source if not s else net
            if s:
                restore(net,packages[d,s])
            before={k:v.clone() for k,v in model.state_dict().items()}
            start=time.perf_counter()
            pred=predict(model,images)
            elapsed=time.perf_counter()-start
            if len(pred)!=len(rows) or any(len(a)>100 or not np.isfinite(a).all() or np.any(a[:,5]!=0) for a in pred):
                raise ValueError("Bad prediction")
            for k,v in model.state_dict().items():
                if not torch.equal(v,before[k]):
                    raise ValueError("Model changed "+k)
            path=folder/(name(t,d,s)+".npz")
            np.savez(path,boxes=np.concatenate(pred),counts=np.array(list(map(len,pred))))
            logs.append(dict(target=t,model=d,seed=s,tiles=len(pred),detections=sum(map(len,pred)),
                             seconds=elapsed,sha256=sha(path.read_bytes())))
            save("inference.csv",logs)
            if i%6==0:
                print(t,i+1,"of 25",len(logs),"total",round(elapsed,2),"s",flush=True)
        check_state(source.base.state_dict(),net.base.state_dict(),True)
    (out/"inference.json").write_text(json.dumps(dict(evaluations=len(logs),gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),deterministic=True,frozen=True),indent=2))

if __name__=="__main__":
    main()
