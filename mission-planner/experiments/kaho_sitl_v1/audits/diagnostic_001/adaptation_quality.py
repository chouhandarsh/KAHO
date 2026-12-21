"""Score the frozen duration sweep and test label-free donor diagnostics."""
from collections import defaultdict
import argparse

import numpy as np

from audit_common import BASE, OUT, REPO, SEEDS, STEPS, digest, protect, read_csv, read_json, save_csv, save_json
from analyze import Bootstrap, group, spearman
from verify_fast_coco import coco_ap100


SIGNALS = (
    "updates", "clipped_fraction", "median_preclip_grad_norm", "mean_image_loss",
    "last_image_loss", "mean_object_loss", "effective_object_loss_share",
    "foreground_mean", "foreground_present_fraction", "adapter_l2",
)


def mean(items):
    items=list(items)
    return float(np.mean(items)) if items else None


def features():
    histories=group(read_csv(REPO/"results/h1/updates.csv"),"domain","seed")
    audit=read_json(REPO/"configs/06_tta.yaml")
    values=[]
    for record in read_csv(REPO/"results/h1/checkpoints.csv"):
        name,seed,step=record["domain"],record["seed"],int(record["step"])
        series=sorted(histories[name,seed],key=lambda r:int(r["step"]))[:step]
        if [int(r["step"]) for r in series]!=list(range(1,step+1)):
            raise ValueError("Discontinuous adaptation prefix")
        updated=[r for r in series if r["updated"]=="True"]
        if len(updated)!=int(record["updates"]):
            raise ValueError("Update count disagrees with checkpoint")
        objects=np.array([int(r["objects"]) for r in series])
        norms=np.array([float(r["grad_norm"]) for r in updated])
        images=np.array([float(r["image_loss"]) for r in series])
        foreground=np.array([float(r["object_loss"]) for r in series])
        weight=.0001  # Fixed kaho_tta.py coefficient on the single-class object loss.
        values.append(dict(
            donor=name,seed=int(seed),step=step,updates=len(updated),update_fraction=len(updated)/step,
            clipped_count=int((norms>audit["clip"]).sum()),
            clipped_fraction=float((norms>audit["clip"]).mean()) if len(updated) else None,
            median_preclip_grad_norm=float(np.median(norms)) if len(updated) else None,
            mean_image_loss=float(images.mean()),last_image_loss=float(images[-1]),
            mean_object_loss=float(foreground.mean()),
            effective_object_loss_share=float(weight*foreground.sum()/(images.sum()+weight*foreground.sum())),
            foreground_total=int(objects.sum()),foreground_mean=float(objects.mean()),
            foreground_present_fraction=float((objects>0).mean()),adapter_l2=float(record["delta_l2"])))
    if len(values)!=72:
        raise ValueError("Unexpected adaptation checkpoint count")
    save_csv(OUT/"adaptation_indicators.csv",values)
    return values


def associations(archive, indicators, boot):
    metrics={(r["donor"],r["seed"]):r for r in indicators if r["step"]==8}
    decisions=group([r for r in archive if r["receiver"]=="fresh"],"site","target","seed")
    results=[]
    individual=[]
    dependency=[]
    for signal in (*SIGNALS,"K_Bk"):
        per_event=defaultdict(list)
        for (site,target,seed), group_rows in decisions.items():
            values=[float(r["K_Bk"]) if signal=="K_Bk" else metrics[r["donor"],int(seed)][signal] for r in group_rows]
            observed=[float(r["DeltaAP_pp"]) for r in group_rows]
            finite=[(x,y) for x,y in zip(values,observed) if x is not None]
            rho=spearman([x for x,_ in finite],[y for _,y in finite])
            individual.append(dict(indicator=signal,site=site,target=target,seed=seed,candidates=len(finite),rho=rho))
            if rho is not None:
                per_event[site].append(rho)
        values={site:mean(rows) for site,rows in per_event.items()}
        results.append(dict(indicator=signal,**boot.scalar(values),defined_groups=sum(map(len,per_event.values())),
                            groups=len(decisions)))
        if signal in ("foreground_mean","mean_object_loss","median_preclip_grad_norm","adapter_l2","mean_image_loss"):
            without=defaultdict(list)
            for (site,target,seed), group_rows in decisions.items():
                clean=[r for r in group_rows if r["donor"]!="hurricane-matthew"]
                pts=[(metrics[r["donor"],int(seed)][signal],float(r["DeltaAP_pp"])) for r in clean]
                pts=[(x,y) for x,y in pts if x is not None]
                rho=spearman([x for x,_ in pts],[y for _,y in pts])
                if rho is not None:
                    without[site].append(rho)
            dependency.append(dict(indicator=signal,full_estimate=boot.scalar(values)["estimate"],
                                   **boot.scalar({site:mean(v) for site,v in without.items()})))
    save_csv(OUT/"indicator_rank_groups.csv",individual)
    save_csv(OUT/"indicator_associations.csv",results)
    save_csv(OUT/"indicator_without_matthew.csv",dependency)

    # Retrospective same-target donor performance is reported only as a supervised diagnostic.
    by=group(archive,"target","receiver")
    evaluated={}
    for r in read_csv(BASE/"evaluations.csv"):
        evaluated[r["target"],r["model"],int(r["seed"])]=float(r["map50_95"])
    identity=[]
    for donor in sorted({r["donor"] for r in archive}):
        if (donor,"source",0) not in evaluated:
            continue
        row=dict(donor=donor,local_gain_pp=100*mean(evaluated[donor,donor,s]-evaluated[donor,"source",0] for s in SEEDS))
        other=[r for r in archive if r["donor"]==donor and r["receiver"]=="fresh"]
        row["external_gain_pp"]=mean(mean(float(r["DeltaAP_pp"]) for r in g) for g in group(other,"site").values())
        identity.append(row)
    save_csv(OUT/"retrospective_local_ap_only.csv",identity)


def duration_scores(archive, boot):
    metadata=read_csv(OUT/"prediction_blocks.csv")
    if len(metadata)!=432 or len({(r["target"],r["donor"],r["seed"],r["step"]) for r in metadata})!=432:
        raise ValueError("Duration inference incomplete")
    originals={(r["target"],r["model"],int(r["seed"])):r for r in read_csv(BASE/"evaluations.csv")}
    results=[]
    for (target,),rows in group(metadata,"target").items():
        with np.load(BASE/"labels"/f"{target}.npz",allow_pickle=False) as labels_archive:
            labels=np.split(labels_archive["boxes"],np.cumsum(labels_archive["counts"])[:-1])
        for r in rows:
            path = OUT/r["file"]
            if digest(path)!=r["sha256"]:
                raise ValueError(f"Changed audit prediction: {path}")
            with np.load(path,allow_pickle=False) as pred:
                if len(pred["counts"])!=len(labels) or pred["counts"].sum()!=len(pred["boxes"]):
                    raise ValueError("Invalid prediction block")
                boxes=np.split(pred["boxes"],np.cumsum(pred["counts"])[:-1])
            metric=coco_ap100(labels,boxes)
            if not metric["detections"]:
                metric["precision"]=None
            outputs={**r,**metric}
            if int(r["step"])==8:
                archived=originals[target,r["donor"],int(r["seed"])]
                for k,v in metric.items():
                    expected=None if archived[k]=="" else float(archived[k])
                    if v!=expected:
                        raise ValueError(f"New scoring does not reproduce step 8: {r['file']}, {k}")
            results.append(outputs)
        save_csv(OUT/"duration_ap.csv",results)
        print(f"Scored {target} across all adapter prefixes",flush=True)
    indexed={(r["target"],r["donor"],int(r["seed"]),int(r["step"])):r for r in results}
    entries=[]
    for row in archive:
        for step in STEPS:
            r=indexed[row["target"],row["donor"],int(row["seed"]),step]
            after=float(r["map50_95"])
            own=float(row["AP_own"])
            entries.append(dict(site=row["site"],target=row["target"],receiver=row["receiver"],donor=row["donor"],
                                seed=int(row["seed"]),step=step,AP_after=after,AP_own=own,gain_pp=100*(after-own),
                                versus_step8_pp=100*(after-float(row["AP_after"]))))
    save_csv(OUT/"duration_paired_outcomes.csv",entries)
    summaries=[]
    for (receiver,step),items in group(entries,"receiver","step").items():
        record=dict(receiver=receiver,step=step,candidate_comparisons=len(items))
        for name,transformation in (("gain_pp",lambda r:r["gain_pp"]),("versus_step8_pp",lambda r:r["versus_step8_pp"]),
                                    ("harm",lambda r:r["gain_pp"]<0)):
            interval=boot.scalar({site:mean(transformation(r) for r in g) for (site,),g in group(items,"site").items()})
            record.update({f"{name}_{k}":v for k,v in interval.items()})
        summaries.append(record)
    save_csv(OUT/"duration_summary.csv",summaries)
    per_donor=[]
    for (state,who,step),values in group(entries,"receiver","donor","step").items():
        per_donor.append(dict(receiver=state,donor=who,step=step,
                              mean_gain_pp=mean(mean(r["gain_pp"] for r in g) for g in group(values,"site").values()),
                              mean_difference_from_step8_pp=mean(mean(r["versus_step8_pp"] for r in g)
                                                               for g in group(values,"site").values())))
    save_csv(OUT/"duration_by_donor.csv",per_donor)
    if (OUT/"distance_components.csv").is_file():
        compat={(r["target"],r["donor"],int(r["seed"]),int(r["step"])):float(r["K"])
                for r in read_csv(OUT/"distance_components.csv")}
        diagnostic=[]
        for (step,),at_step in group([r for r in entries if r["receiver"]=="fresh"],"step").items():
            event=defaultdict(list)
            for (site,target,seed),rows in group(at_step,"site","target","seed").items():
                r=spearman([compat[target,v["donor"],seed,step] for v in rows],[v["gain_pp"] for v in rows])
                if r is not None:
                    event[site].append(r)
            diagnostic.append(dict(step=step,**boot.scalar({e:mean(r) for e,r in event.items()}),
                                   evaluated_groups=sum(map(len,event.values()))))
        save_csv(OUT/"duration_compatibility_ranks.csv",diagnostic)
    save_json(OUT/"duration_audit.json",dict(scored_blocks=len(results),step8_metric_agreement=144,
            compared_rows=len(entries),same_step8_own_baselines=True,selection_threshold_changed=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indicators-only",action="store_true")
    args=parser.parse_args()
    protect()
    archive=read_csv(BASE/"donor_matrix.csv")
    boots=Bootstrap(sorted({r["site"] for r in archive}),2000,12017)
    indicators=features()
    associations(archive,indicators,boots)
    if not args.indicators_only:
        duration_scores(archive,boots)
