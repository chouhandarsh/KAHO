"""Conditional validation uncertainty from fixed, paired precomputed predictions."""
import importlib,json
import numpy as np
boot=importlib.import_module("07_bootstrap")
prep=importlib.import_module("12_prepare")
out=prep.out


def main():
    prep.guard()
    measurements=prep.read(out/"results.csv")
    tiles=prep.read(out/"tiles.csv")
    rng=np.random.default_rng(12017)
    report=[]
    for target in prep.conf["targets"]:
        rows=[r for r in tiles if r["target"]==target]
        runs=[r for r in measurements if r["target"]==target]
        labels=[]
        for row in rows:
            with np.load(row["file"]) as data:
                y=data["truth"]
                if prep.sha(y.tobytes())!=row["labels_sha"]:
                    raise ValueError("Label mismatch")
                labels.append(y)
        groups,index=np.unique([r["group"] for r in rows],return_inverse=True)
        count=np.array(list(map(len,labels)))
        matches={}
        for r in runs:
            for role in ("source","own","donor"):
                name=target+"_"+role
                if role!="source":
                    name+="_"+r["step"]+"_"+r["seed"]
                if name not in matches:
                    with np.load(out/(name+".npz")) as arrays:
                        preds=[arrays[f"arr_{i}"] for i in range(len(rows))]
                    matches[name]=boot.cached_matches(labels,preds)
                    ap=boot.ap(matches[name],np.ones_like(count),count.sum())
                    np.testing.assert_allclose(ap,[float(r[role+"_"+k]) for k in ("map50","map50_95")],atol=1e-12,rtol=0)
        draws=[]
        for i in range(2000):
            w=np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))[index]
            n=w@count
            if not n:
                raise ValueError("No positive boxes")
            seeds=rng.choice([r["seed"] for r in runs],size=3)
            source=boot.ap(matches[target+"_source"],w,n)
            diffs={}
            for s in set(seeds):
                donor=boot.ap(matches[target+"_donor_8_"+s],w,n)
                own=boot.ap(matches[target+"_own_8_"+s],w,n)
                diffs[s]=np.r_[donor-source,donor-own]
            draws.append(100*np.mean([diffs[s] for s in seeds],axis=0))
        keys=["map50_vs_source_pp","map50_95_vs_source_pp","map50_vs_own_pp","map50_95_vs_own_pp"]
        np.savetxt(out/(target+"_bootstrap.csv"),draws,delimiter=",",header=",".join(keys),comments="")
        for key,(lo,hi) in zip(keys,np.percentile(draws,[2.5,97.5],axis=0).T):
            report.append(dict(target=target,contrast=key,mean=np.mean([float(r[key]) for r in runs]),lo=lo,hi=hi))
        print(report[-4:],flush=True)
    prep.write("intervals.csv",report)


if __name__=="__main__":
    main()
