"""Verify donor provenance and calculate diagnostic distances. No labeled data."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
from kaho_similarity import describe,symmetric_kl,compatibility

out=Path("results/h1")
settings=json.loads(Path("configs/11_h1.yaml").read_text(encoding="utf-8-sig"))
eps,tau=settings["epsilon"],settings["diagnostic_tau"]


def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def measure(p,q):
    mu,v=p
    nu,w=q
    a,b=np.maximum(v,eps),np.maximum(w,eps)
    delta=(mu-nu)**2
    def kl(x,y):
        return .5*np.sum(np.log(y/x)+(x+delta)/y-1)
    d=symmetric_kl(p,q,eps)
    np.testing.assert_allclose(d,(kl(a,b)+kl(b,a))/2,rtol=1e-12,atol=1e-12)
    terms=.25*(a/b+b/a-2+delta*(1/a+1/b))
    return dict(D=d,K=compatibility(d,tau),mean_term=.25*np.sum(delta*(1/a+1/b)),
                top_dimension_share=terms.max()/d if d else 0.,floored=int((v<eps).sum()+(w<eps).sum()))


def matrix(name,domains,m):
    write(name,[dict(donor=d,**dict(zip(domains,row))) for d,row in zip(domains,m)])


def main():
    from kaho_tta import decode_payload,cfg,sha
    if sha((out/"locked_parents.csv").read_bytes())!=settings["pins"]["results/h1_audit/proposed_parents.csv"]:
        raise ValueError("Changed manifest")
    rows=read("locked_parents.csv")
    steps=read("updates.csv")
    packages=read("checkpoints.csv")
    with np.load(out/"h0.npz") as cache:
        f=dict(zip(cache["ids"].tolist(),cache["features"]))
    if len(f)!=128 or set(f)!={r["parent_id"] for r in rows if r["split"] in ("ADAPT","DESC_B")}:
        raise ValueError("Feature coverage")
    domains=sorted({r["domain"] for r in rows})
    role={r["domain"]:r["target"] for r in rows}
    ids={(d,s):[r["parent_id"] for r in rows if r["domain"]==d and r["split"]==s]
         for d in domains for s in ("ADAPT","DESC_B")}
    targets={d:describe([f[i] for i in ids[d,"DESC_B"]]) for d in domains}
    np.savez(out/"target_descriptors.npz",domains=domains,means=[v[0] for v in targets.values()],
             variances=[v[1] for v in targets.values()])
    donors={}
    for r in packages:
        d,seed,n=r["domain"],int(r["seed"]),int(r["step"])
        data=Path(r["payload"]).read_bytes()
        if sha(data)!=r["sha256"]:
            raise ValueError("Digest mismatch")
        p=decode_payload(data)
        log=[s for s in steps if s["domain"]==d and int(s["seed"])==seed]
        if [s["parent"] for s in log]!=np.random.default_rng(seed).permutation(ids[d,"ADAPT"]).tolist():
            raise ValueError("Order mismatch")
        names=[s["parent"] for s in log[:n] if s["updated"]=="True"][-cfg["window"]:]
        if (p["seed"],p["step"],p["parents"])!=(seed,n,names) or names!=r["contributors"].split("|"):
            raise ValueError("Provenance mismatch")
        donor=(p["mean"].numpy(),p["variance"].numpy())
        for expected,actual in zip(describe([f[i] for i in names]),donor):
            np.testing.assert_array_equal(expected,actual)
        donors[d,seed,n]=donor
    if len(donors)!=72 or len(steps)!=192:
        raise ValueError("Incomplete run")
    n=settings["primary_step"]
    records=[]
    for seed in cfg["seeds"]:
        for d in domains:
            for b in domains:
                records.append(dict(seed=seed,donor=d,target=b,target_role=role[b],own=d==b,step=n,
                                    **measure(donors[d,seed,n],targets[b])))
    write("compatibility.csv",records)
    matrices={}
    for k in ("D","K"):
        arr=np.array([r[k] for r in records]).reshape(len(cfg["seeds"]),8,8)
        matrices[k]=arr
        matrix(k+"_mean.csv",domains,arr.mean(0))
        for seed,a in zip(cfg["seeds"],arr):
            matrix(k+"_"+str(seed)+".csv",domains,a)
    same=np.array([[symmetric_kl(targets[a],targets[b],eps) for b in domains] for a in domains])
    np.testing.assert_allclose(same,same.T,rtol=1e-12)
    np.testing.assert_array_equal(same.diagonal(),np.zeros(8))
    matrix("descriptor_only_D.csv",domains,same)
    K=matrices["K"]
    off=K[:,~np.eye(8,dtype=bool)]
    own=K.diagonal(axis1=1,axis2=2)
    if not np.isfinite(K).all() or (K<0).any() or (K>1).any():
        raise ValueError("Invalid K")
    result=dict(temperature=tau,epsilon=eps,measurements=len(records),external_rows=off.size,
                external_min=float(off.min()),external_max=float(off.max()),external_median=float(np.median(off)),
                near_zero=int((off<settings["near_zero"]).sum()),exact_zero=int((off==0).sum()),
                near_one=int((off>1-settings["near_zero"]).sum()),own_median=float(np.median(own)),
                own_max_count=int((K.argmax(axis=1)==np.arange(8)).sum()),
                max_seed_spread=float(np.ptp(K,axis=0).max()),max_floored=max(r["floored"] for r in records),
                max_dimension_share=float(max(r["top_dimension_share"] for r in records)))
    print(result)
    (out/"diagnostics.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
