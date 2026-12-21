"""Run the previously locked alternative-distance and top-k donor checks."""
import argparse
import importlib
from pathlib import Path

import numpy as np

from analyze import Bootstrap, group
from common import DEFAULT_RUN, read_csv, repo_python, save_csv
from freeze import validate_lock


def main(run):
    validate_lock(run)
    repo_python(run)
    distances=importlib.import_module("12_analysis").distances
    direct=run/"satellite_h1"
    stage=direct if (direct/"donor_matrix.csv").is_file() else run/"satellite_h1_exact"
    rows=read_csv(stage/"donor_matrix.csv")
    if len(rows)!=252:
        raise ValueError("Expected the complete held-out matrix")
    manifest=read_csv("results/h1/locked_parents.csv")
    roles=group(manifest,"domain","split")
    with np.load("results/h1/h0.npz",allow_pickle=False) as f:
        vectors=dict(zip(f["ids"].tolist(),f["features"]))
    def samples(name,role):
        block=np.stack([vectors[r["parent_id"]] for r in roles[name,role]])
        if block.shape!=(8,896):
            raise ValueError("Descriptor sample set changed")
        return block

    averages=[]
    for (site,target,receiver,donor),records in group(rows,"site","target","receiver","donor").items():
        if len(records)!=3:
            raise ValueError("Order block is missing")
        alt=distances(samples(donor,"ADAPT"),samples(target,"DESC_B"))
        averages.append(dict(site=site,target=target,receiver=receiver,donor=donor,
                             mean_K=float(np.mean([float(r["K_Bk"]) for r in records])),
                             mean_gain_pp=float(np.mean([float(r["DeltaAP_pp"]) for r in records])),**alt))
    save_csv(stage/"directed_pair_means.csv",averages)
    policies={"K":("mean_K",-1),"Euclidean":("euclidean",1),"cosine":("cosine",-1),
              "Frechet":("frechet_squared",1),"MMD":("mmd_squared",1)}
    selections=[]
    for (site,target,receiver),records in group(averages,"site","target","receiver").items():
        optimum=max(r["mean_gain_pp"] for r in records)
        best=[r for r in records if r["mean_gain_pp"]==optimum]
        for policy,(metric,sign) in policies.items():
            ranked=sorted(records,key=lambda r:(sign*r[metric],r["donor"]))
            selections.append(dict(site=site,target=target,receiver=receiver,rule=policy,
                                   first=ranked[0]["donor"],best_ties=len(best),
                                   top1=float(ranked[0] in best),top3=float(any(r in best for r in ranked[:3])),
                                   regret_pp=optimum-ranked[0]["mean_gain_pp"]))
        n,k=len(records),len(best)
        top3=1-np.prod([(max(0,n-k-i))/(n-i) for i in range(min(3,n))])
        selections.append(dict(site=site,target=target,receiver=receiver,rule="expected_random",
                               first="",best_ties=k,top1=k/n,top3=float(top3),
                               regret_pp=optimum-float(np.mean([r["mean_gain_pp"] for r in records]))))
    save_csv(stage/"selection_baseline_by_grid.csv",selections)
    boot=Bootstrap(sorted({r["site"] for r in selections}),2000,12017)
    summaries=[]
    for (receiver,rule),subset in group(selections,"receiver","rule").items():
        by_site=group(subset,"site")
        r=dict(receiver=receiver,rule=rule)
        for measure in ("top1","top3","regret_pp"):
            interval=boot.scalar({site:float(np.mean([v[measure] for v in local]))
                                  for (site,),local in by_site.items()})
            r.update({measure+"_"+key: interval[key] for key in ("estimate","lower","upper")})
        summaries.append(r)
    save_csv(stage/"selection_baselines.csv",summaries)
    print(stage/"selection_baselines.csv",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    main(parser.parse_args().run.resolve())
