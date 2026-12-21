"""Verify an accelerated COCO AP100 scorer on all available direct COCOeval blocks."""
import argparse
from pathlib import Path

import numpy as np
from numba import njit

from common import DEFAULT_RUN, digest, read_csv, read_json, repo_python, save_csv, save_json
from freeze import validate_lock
from h1 import archive_predictions, check_tile_index, make_matrix

IOU = np.linspace(.5,.95,10)
RECALL = np.linspace(0,1,101)


@njit
def tile_matches(ground, detect, thresholds):
    g=len(ground)
    d=len(detect)
    table=np.zeros((d,g),dtype=np.float64)
    for i in range(d):
        left,top,right,bottom=detect[i,:4]
        area=(right-left)*(bottom-top)
        for j in range(g):
            x1,y1,x2,y2=ground[j]
            overlap_w=min(right,x2)-max(left,x1)
            overlap_h=min(bottom,y2)-max(top,y1)
            if overlap_w>0 and overlap_h>0:
                intersection=overlap_w*overlap_h
                union=area+(x2-x1)*(y2-y1)-intersection
                table[i,j]=intersection/union
    matches=np.zeros((len(thresholds),d),dtype=np.bool_)
    for k in range(len(thresholds)):
        used=np.zeros(g,dtype=np.bool_)
        for i in range(d):
            largest=thresholds[k]
            selected=-1
            for j in range(g):
                if not used[j] and table[i,j]>=largest:
                    largest=table[i,j]
                    selected=j
            if selected>=0:
                used[selected]=True
                matches[k,i]=True
    return matches


def coco_ap100(labels,preds):
    """Single category, all areas, no ignored/crowd boxes, max 100 detections."""
    n_truth=sum(map(len,labels))
    if not n_truth or len(labels)!=len(preds):
        raise ValueError("Unscorable prediction/label set")
    scores, assignments=[], []
    for truth,pred in zip(labels,preds):
        v=truth.astype(np.float64)
        if np.any(v[:,0]!=0) or np.any(pred[:,5]!=0) or len(pred)>100:
            raise ValueError("Scorer supports one category and AP100 only")
        x,y,w,h=v[:,1:].T
        left,top=(x-w/2)*512,(y-h/2)*512
        g=np.column_stack([left,top,left+w*512,top+h*512])
        p=pred[np.argsort(-pred[:,4],kind="mergesort")].astype(np.float64)
        scores.append(p[:,4])
        assignments.append(tile_matches(g,p,IOU))
    conf=np.concatenate(scores)
    order=np.argsort(-conf,kind="mergesort")
    hit=np.concatenate(assignments,axis=1)[:,order]
    tp,fp=np.cumsum(hit,axis=1),np.cumsum(~hit,axis=1)
    recall=tp/n_truth
    precision=tp/(tp+fp+np.spacing(1))
    ap=np.zeros((len(IOU),len(RECALL)))
    for i in range(len(IOU)):
        indices=np.searchsorted(recall[i],RECALL,side="left")
        monotonic=np.maximum.accumulate(precision[i,::-1])[::-1]
        valid=indices<len(conf)
        ap[i,valid]=monotonic[indices[valid]]
    keep=conf[order]>=.25
    matched,count=int(hit[0,keep].sum()),int(keep.sum())
    return dict(map50=float(ap[0].mean()),map50_95=float(ap.mean()),precision=matched/max(1,count),
                recall=matched/n_truth,tp=matched,detections=count)


def verify_reference(folder, direct_records, metrics):
    equivalence=[]
    for row in direct_records:
        block=metrics[row["target"],row["model"],int(row["seed"])]
        if block["prediction_sha256"]!=row["prediction_sha256"]:
            raise ValueError("Direct and accelerated input mismatch")
        errors=[]
        for key in ("map50","map50_95","recall","precision","tp","detections"):
            expected=None if row[key]=="" else float(row[key])
            observed=block[key]
            if expected is None or observed is None:
                if expected is not observed:
                    raise ValueError(f"Undefined mismatch: {key}")
                continue
            errors.append(abs(observed-expected))
        error=max(errors,default=0.)
        equivalence.append(dict(target=row["target"],model=row["model"],seed=row["seed"],
                                max_absolute_metric_difference=error,prediction_sha256=row["prediction_sha256"]))
    save_csv(folder/"scorer_equivalence.csv",equivalence)
    max_error=max(row["max_absolute_metric_difference"] for row in equivalence)
    if max_error>1e-12:
        raise ValueError("Accelerated scoring differs from direct COCOeval beyond tolerance")
    return len(equivalence),max_error


def main(run, refresh_only=False):
    validate_lock(run)
    direct=run/"satellite_h1"
    direct_path=direct/"evaluations.csv"
    direct_records=read_csv(direct_path)
    if len(direct_records)<100:
        raise ValueError("Wait for at least 100 direct reference blocks")
    folder=run/"satellite_h1_exact"
    if refresh_only:
        metrics={}
        for row in read_csv(folder/"evaluations.csv"):
            for key in ("map50","map50_95","recall","precision","tp","detections"):
                row[key]=float(row[key]) if row[key]!="" else None
            metrics[row["target"],row["model"],int(row["seed"])]=row
        count,max_error=verify_reference(folder,direct_records,metrics)
        audit=read_json(folder/"audit.json")
        audit.update(direct_coco_reference_blocks=count,max_metric_difference=max_error)
        save_json(folder/"audit.json",audit)
        print(f"Direct scorer agreement across {count} blocks: max difference {max_error:.3e}",flush=True)
        return
    folder.mkdir(exist_ok=True)
    repo_python(run)
    conf=read_json("configs/13_test.yaml")
    calibration=read_json("results/h1_validation/calibration.json")
    parents=read_csv("results/h1/locked_parents.csv")
    tiles=read_csv("results/h1_test/tiles.csv")
    audit=check_tile_index(tiles,parents)
    metrics=archive_predictions(folder,tiles,False,coco_ap100)
    count,max_error=verify_reference(folder,direct_records,metrics)
    direct_hashes={}
    for file in ("compatibility_before_scoring.csv","payloads.csv"):
        content=(direct/file).read_bytes()
        (folder/file).write_bytes(content)
        direct_hashes[file]=digest(folder/file)
    scores={(r["target"],r["candidate"],int(r["seed"])):(float(r["D_sym"]),float(r["K"]))
            for r in read_csv(folder/"compatibility_before_scoring.csv")}
    inventory={(r["donor"],int(r["seed"])):dict(r,bytes=int(r["bytes"]),timestamp_ns=int(r["timestamp_ns"]))
               for r in read_csv(folder/"payloads.csv")}
    history={(r["domain"],"ADAPT"):r["event"] for r in parents if r["split"]=="ADAPT"}
    rows=make_matrix(metrics,scores,inventory,history,254,calibration["zeta"],conf["seeds"],False)
    if len(rows)!=252 or len(metrics)!=150:
        raise ValueError("Incomplete accelerated experiment")
    save_csv(folder/"donor_matrix.csv",rows)
    save_csv(folder/"negative_transfers.csv",
             sorted((r for r in rows if r["DeltaAP_pp"]<0),key=lambda r:-r["K_Bk"]),list(rows[0]))
    save_json(folder/"audit.json",dict(
        **audit,donor_rows=len(rows),evaluated_model_blocks=len(metrics),source_descriptor_n=254,
        descriptor_dimension=896,epsilon=calibration["epsilon"],tau=calibration["tau"],
        validation_threshold=calibration["zeta"],classification="frozen xBD satellite archive replay",
        direct_coco_reference_blocks=count,max_metric_difference=max_error,
        compatibility_and_payload_index_sha256=direct_hashes,
    ))
    print(f"Direct scorer agreement across {count} blocks: max difference {max_error:.3e}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    parser.add_argument("--refresh-reference",action="store_true")
    options=parser.parse_args()
    main(options.run.resolve(),options.refresh_reference)
