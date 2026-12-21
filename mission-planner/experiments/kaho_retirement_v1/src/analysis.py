"""Seed-paired inference and transparent descriptive tables."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from retirement_run import Tables,read
from versioned import ROOT

METRICS=(
    "productive_survey_s","completed_wu","survey_completion_pct","completion_probability_pct",
    "completion_s","deadline_capped_completion_s","energy_j","energy_per_wu","serialization_j",
    "radio_upload_j","preservation_j","serialization_s","radio_upload_s","preservation_s",
    "mean_landing_j","mean_excess_landing_j","mean_retirement_excess_j","min_landing_j",
    "battery_retirements","replacement_events","uploads_succeeded","uploads_failed","cached_skips",
    "skipped_preservation","safety_interventions","reserve_shortages","deadline_violations","unfinished_wu",
    "route_delay_grid_s","route_censored","observation_interruption_grid_s",
    "observation_censored","energy_safety_violations")


@lru_cache(maxsize=None)
def bootstrap_weights(n,seed,draws):
    generator=np.random.default_rng(seed+n)
    return generator.multinomial(n,np.full(n,1/n),size=draws)


def descriptive(values,rng,draws):
    n=len(values)
    if n==0:
        return dict(n=0,mean=None,median=None,sd=None,lower95=None,upper95=None)
    x=np.array(values)
    interval=[None,None]
    if n>=2:
        weights=bootstrap_weights(n,rng,draws)
        boot=np.einsum("ij,j->i",weights,x)/n
        interval=[float(v) for v in np.quantile(boot,[.025,.975])]
    return dict(n=n,mean=float(x.mean()),median=float(np.median(x)),
                sd=float(x.std(ddof=1)) if n>=2 else None,lower95=interval[0],upper95=interval[1])


def wilson(values):
    n=len(values)
    p=sum(values)/(100*n)
    z=1.959963984540054
    denominator=1+z*z/n
    center=(p+z*z/(2*n))/denominator
    radius=z*(p*(1-p)/n+z*z/(4*n*n))**.5/denominator
    return 100*max(0.,center-radius),100*min(1.,center+radius)


def contrasts(scenario):
    yield "Dynamic-KAHO","Dynamic-NoKT"
    yield "Dynamic-KAHO","Dynamic-FullModel"
    yield "Dynamic-FullModel","Dynamic-NoKT"
    if scenario=="default":
        for threshold in (20,25,30):
            yield "Dynamic-KAHO",f"Fixed-{threshold}-KAHO"
            yield "Dynamic-NoKT",f"Fixed-{threshold}-NoKT"
            yield f"Fixed-{threshold}-KAHO",f"Fixed-{threshold}-NoKT"


def analyze(root):
    meta=json.loads((root/"raw/metadata.json").read_text(encoding="utf8"))
    seed=meta["protocol"]["bootstrap_seed"]
    draws=meta["protocol"]["bootstrap_draws"]
    final={str(s) for s in meta["lock"]["final_seeds"]}
    grouped=defaultdict(dict)
    for row in read(root/"raw/missions.csv"):
        key=row["scenario"],row["policy"]
        assert row["seed"] not in grouped[key]
        grouped[key][row["seed"]]=row
    assert all(set(rows)==final for rows in grouped.values())
    with ExitStack() as stack:
        table=Tables(root,stack)
        for (scenario,policy),runs in grouped.items():
            for metric in METRICS:
                vals=[float(r[metric]) for r in runs.values() if r[metric]!=""]
                stats=descriptive(vals,seed,draws)
                method="seed_bootstrap"
                if metric=="completion_probability_pct":
                    stats["lower95"],stats["upper95"]=wilson(vals)
                    method="wilson"
                table.add("summary",dict(scenario=scenario,policy=policy,metric=metric,
                                         ci_method=method,**stats))
            mission_fail=Counter(r["failure_reason"] for r in runs.values() if r["failure_reason"])
            preservation_skips=Counter()
            for r in runs.values():
                for reason in filter(None,r["skipped_reasons"].split("|")):
                    name,n=reason.split(":")
                    preservation_skips[name]+=int(n)
            for domain,causes in (("mission",mission_fail),("preservation_skip",preservation_skips)):
                for reason,n in sorted(causes.items()):
                    table.add("failure_causes",dict(scenario=scenario,policy=policy,domain=domain,reason=reason,n=n))
            drops=sum(int(r["uploads_failed"]) for r in runs.values())
            if drops:
                table.add("failure_causes",dict(scenario=scenario,policy=policy,
                                                domain="transmission",reason="link_drop",n=drops))
        for scenario in dict.fromkeys(k[0] for k in grouped):
            for left,right in contrasts(scenario):
                a,b=grouped[scenario,left],grouped[scenario,right]
                for metric in METRICS:
                    matched=[i for i in sorted(a) if a[i][metric]!="" and b[i][metric]!=""]
                    delta=[float(a[i][metric])-float(b[i][metric]) for i in matched]
                    table.add("paired_differences",dict(
                        scenario=scenario,left=left,right=right,metric=metric,
                        **descriptive(delta,seed,draws)))
    print(len(grouped),"matched setting-policy groups summarized",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    analyze(parser.parse_args().out)
