"""Post-run diagnostics only. Re-extract bypassed descriptors and replay Matthew without changing settings."""
from kaho_tta import System,Online,cfg,decode_payload,check_state,sha
from kaho_similarity import describe,symmetric_kl
from pathlib import Path
import importlib,csv,numpy as np,torch,json
stage=importlib.import_module("11_donors")
out=stage.out
rows,lookup,pixels=stage.lock()
with np.load(out/"h0.npz") as z:
    cache=dict(zip(z["ids"].tolist(),z["features"]))
net=System()
net.bypass=True
matthew={}
with torch.no_grad():
    for pid,z in cache.items():
        x=torch.from_numpy(stage.tile_input(lookup[pid])).contiguous().cuda().float()/255
        net(x)
        fresh=torch.cat([net.features[str(k)].mean((2,3)) for k in cfg["layers"]],1).mean(0)
        np.testing.assert_array_equal(z,fresh.cpu().numpy())
        if pid.startswith("hurricane-matthew"):
            matthew[pid]=x
print("Reproduced",len(cache),"vectors",flush=True)
net.bypass=False
ref=torch.load("checkpoints/tta/source_stats.pt",map_location="cuda",weights_only=True)
state=Online(net,ref["stats"],ref["ref"])
seed=cfg["seeds"][0]
log=[r for r in stage.read(out/"updates.csv") if r["domain"]=="hurricane-matthew" and int(r["seed"])==seed]
scores=[]
for r in log:
    x=matthew[r["parent"]]
    with torch.no_grad():
        raw=net(x)[0]
        if raw.shape[1]!=5:
            raise ValueError("Expected single class")
        peak=raw[:,4].max().item()
    obs=state.step(x)
    if any(str(v)!=r[k] for k,v in obs.items()):
        raise ValueError("Replay mismatch")
    scores.append(dict(parent=r["parent"],step=r["step"],max_raw_score=peak,objects=obs["objects"]))
stage.write("matthew_scores.csv",scores)
hashes={}
for r in stage.read(out/"checkpoints.csv"):
    if int(r["step"])!=8:
        continue
    p=decode_payload(Path(r["payload"]).read_bytes())
    if r["domain"]=="hurricane-matthew" and int(r["seed"])==seed:
        check_state(net.adapters.state_dict(),p["adapters"],True)
    digest=sha(b"".join(t.numpy().tobytes() for k,t in sorted(p["adapters"].items())))
    hashes.setdefault(r["domain"],set()).add(digest)
features={}
for r in rows:
    if r["split"] in ("ADAPT","DESC_B"):
        features.setdefault((r["domain"],r["split"]),[]).append(cache[r["parent_id"]])
summary=[]
for r in stage.read(out/"compatibility.csv"):
    if int(r["seed"])!=seed:
        continue
    donor,target=r["donor"],r["target"]
    a=np.array(features[donor,"ADAPT"])
    b=np.array(features[target,"DESC_B"])
    ds=[]
    for i in range(8):
        for left,right in [(np.delete(a,i,0),b),(a,np.delete(b,i,0))]:
            ds.append(symmetric_kl(describe(left),describe(right),stage.settings["epsilon"]))
    summary.append(dict(donor=donor,target=target,D=r["D"],min_leave_one_out_D=min(ds),
                        max_leave_one_out_D=max(ds),mean_fraction=float(r["mean_term"])/float(r["D"]),
                        median_donor_var=np.median(a.var(0,dtype=np.float64)),
                        median_target_var=np.median(b.var(0,dtype=np.float64))))
stage.write("sensitivity.csv",summary)
result=dict(reproduced=len(cache),unique_weights={k:len(v) for k,v in hashes.items()},
            matthew_peak=max(r["max_raw_score"] for r in scores),seed=seed)
print(result)
(out/"verification.json").write_text(json.dumps(result,indent=2))
