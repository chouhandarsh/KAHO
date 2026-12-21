"""Decompose the original AP over its existing IoU grid without changing the primary endpoint."""
from collections import defaultdict

import numpy as np

from audit_common import BASE, OUT, read_csv, save_csv, verify_preserved
from analyze import Bootstrap, group, spearman
from verify_fast_coco import IOU, RECALL, tile_matches


def per_iou(truth, preds):
    scores=[]
    matched=[]
    n=sum(map(len,truth))
    for labels, boxes in zip(truth,preds):
        x,y,w,h=labels.astype(np.float64)[:,1:].T
        l,t=(x-w/2)*512,(y-h/2)*512
        gt=np.column_stack((l,t,l+w*512,t+h*512))
        box=boxes[np.argsort(-boxes[:,4],kind="stable")].astype(np.float64)
        scores.append(box[:,4])
        matched.append(tile_matches(gt,box,IOU))
    order=np.argsort(-np.concatenate(scores),kind="stable")
    hit=np.concatenate(matched,axis=1)[:,order]
    tp=np.cumsum(hit,axis=1)
    fp=np.cumsum(~hit,axis=1)
    recall=tp/n
    precision=tp/(tp+fp+np.spacing(1))
    area=[]
    for r,p in zip(recall,precision):
        locations=np.searchsorted(r,RECALL,side="left")
        valid=locations<len(order)
        envelope=np.maximum.accumulate(p[::-1])[::-1]
        area.append(envelope[locations[valid]].sum()/len(RECALL))
    return np.asarray(area)


def main():
    verify_preserved()
    archive=read_csv(BASE/"evaluations.csv")
    blocks={}
    for (target,),rows in group(archive,"target").items():
        with np.load(BASE/"labels"/f"{target}.npz",allow_pickle=False) as a:
            truth=np.split(a["boxes"],np.cumsum(a["counts"])[:-1])
        for row in rows:
            with np.load(BASE/row["prediction_file"],allow_pickle=False) as p:
                detections=np.split(p["boxes"],np.cumsum(p["counts"])[:-1])
            values=per_iou(truth,detections)
            np.testing.assert_allclose([values[0],values.mean()],
                                       [float(row["map50"]),float(row["map50_95"])],rtol=0,atol=1e-15)
            blocks[target,row["model"],int(row["seed"])]=values
    rows=[r for r in read_csv(BASE/"donor_matrix.csv") if r["receiver"]=="fresh"]
    groups=group(rows,"site","target","seed")
    boots=Bootstrap(sorted({r["site"] for r in rows}),2000,12017)
    output=[]
    for i,threshold in enumerate(IOU):
        by_event=defaultdict(list)
        for (site,target,seed),pool in groups.items():
            oracle=blocks[target,"source",0][i]
            score=[float(r["K_Bk"]) for r in pool]
            gains=[blocks[target,r["donor"],int(seed)][i]-oracle for r in pool]
            rho=spearman(score,gains)
            if rho is not None:
                by_event[site].append(rho)
        summary=boots.scalar({k:float(np.mean(v)) for k,v in by_event.items()})
        output.append(dict(iou=float(threshold),**summary,defined_groups=sum(map(len,by_event.values()))))
    save_csv(OUT/"iou_rank_profile.csv",output)
    print("Decomposed all archived blocks on the unchanged ten-point IoU grid",flush=True)


if __name__=="__main__":
    main()
