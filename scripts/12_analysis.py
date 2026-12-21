"""Validation-only decisions and reference donor distances."""
import importlib,json
import numpy as np
from kaho_similarity import describe,symmetric_kl,compatibility
prep=importlib.import_module("12_prepare")
out,conf=prep.out,prep.conf


def distances(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    a,b=x.mean(0),y.mean(0)
    u=(x-a)/np.sqrt(len(x))
    v=(y-b)/np.sqrt(len(y))
    # Nuclear norm equals trace of the square root covariance product.
    fd2=np.sum((a-b)**2)+np.sum(u**2)+np.sum(v**2)-2*np.linalg.svd(u@v.T,compute_uv=False).sum()
    z=np.vstack([x,y])
    sq=np.maximum(0,(z*z).sum(1)[:,None]+(z*z).sum(1)[None,:]-2*z@z.T)
    np.fill_diagonal(sq,0)
    bandwidth=np.median(sq[np.triu_indices(len(z),1)])
    if bandwidth<=0 or not np.linalg.norm(a)*np.linalg.norm(b):
        raise ValueError("Degenerate kernel or cosine")
    kernel=np.exp(-sq/(2*bandwidth))
    w=np.r_[np.ones(len(x))/len(x),-np.ones(len(y))/len(y)]
    return dict(euclidean=np.linalg.norm(a-b),cosine=a@b/(np.linalg.norm(a)*np.linalg.norm(b)),
                frechet_squared=max(0.,fd2),mmd_squared=max(0.,w@kernel@w),bandwidth_squared=bandwidth)


def main():
    manifest=prep.guard()
    results=prep.read(out/"results.csv")
    if len(results)!=6:
        raise ValueError("Incomplete")
    with np.load(out/"validation_features.npz") as f:
        z=dict(zip(f["ids"].tolist(),f["features"]))
    def samples(d,role):
        x=np.array([z[r["parent_id"]] for r in manifest if r["domain"]==d and r["split"]==role])
        if x.shape!=(8,896):
            raise ValueError("Wrong feature count")
        return x
    means=[]
    baselines=[]
    for d in conf["targets"]:
        for step in (2,4,8):
            rows=[r for r in prep.read(out/"all_steps.csv") if r["target"]==d and int(r["step"])==step]
            if {int(r["seed"]) for r in rows}!={1729,2718,31415} or len(rows)!=3:
                raise ValueError("Seed coverage")
            record=dict(target=d,donor=rows[0]["donor"],step=step)
            record.update({k:float(np.mean([float(r[k]) for r in rows])) for k in rows[0] if k not in (*record,"seed")})
            means.append(record)
        y=samples(d,"DESC_B")
        for role in ("donor","own"):
            name=record["donor"] if role=="donor" else d
            x=samples(name,"ADAPT")
            D=symmetric_kl(describe(x),describe(y),conf["epsilon"])
            np.testing.assert_allclose(D,record[role+"_D"],rtol=1e-12)
            baselines.append(dict(target=d,role=role,donor=name,D=D,**distances(x,y)))
    prep.write("means.csv",means)
    prep.write("baselines.csv",baselines)
    primary=[r for r in means if r["step"]==8]
    threshold=float(np.median([r["donor_D"] for r in primary]))
    temp=[]
    for tau in conf["temperature_grid"]:
        for r in primary:
            temp.append(dict(target=r["target"],tau=tau,K=compatibility(r["donor_D"],tau),
                             zeta=compatibility(threshold,tau),accept=r["donor_D"]<=threshold))
    prep.write("temperature.csv",temp)
    metrics=[]
    for metric in ("map50_95","map50"):
        for base in ("source","own"):
            scores=np.array([r["donor_K"] for r in primary])
            gain=np.array([r[metric+"_vs_"+base+"_pp"] for r in primary])
            select=scores>=compatibility(threshold,conf["tau"])
            good=gain>0
            auc=None
            if good.any() and (~good).any():
                diff=scores[good,None]-scores[~good]
                auc=float(np.mean((diff>0)+0.5*(diff==0)))
            metrics.append(dict(metric=metric,baseline=base,positive=int(good.sum()),negative=int((gain<0).sum()),
                                auroc=auc,precision=float(good[select].mean()) if select.any() else None,
                                recall=float(select[good].mean()) if good.any() else None))
    result=dict(tau=conf["tau"],epsilon=conf["epsilon"],D_cutoff=threshold,zeta=compatibility(threshold,conf["tau"]),
                distinct_external_directions=len(primary),calibration_status="exploratory only",metrics=metrics)
    (out/"calibration.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
