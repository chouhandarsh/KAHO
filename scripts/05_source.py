"""Train source on California only, select by COCO AP, verify fresh reload."""
from kaho_source import cfg, out, weights, make_model, load_data, predict, coco_metrics, sha
import csv, json, math, time, sys
import torch
import numpy as np


def train():
    if weights.exists() or (out/"epochs.csv").exists():
        raise FileExistsError("Archive the prior source run before training again")
    out.mkdir(parents=True,exist_ok=True)
    weights.parent.mkdir(exist_ok=True)
    model = make_model()
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    frozen = {k:v.clone() for k,v in model.model[:10].state_dict().items()}
    params = [p for p in model.parameters() if p.requires_grad]
    print("trainable",sum(p.numel() for p in params),flush=True)
    opt = torch.optim.AdamW(params,lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    x,labels,_ = load_data("TRAIN")
    val,truth,_ = load_data("SOURCE_VAL")
    rng = np.random.default_rng(cfg["seed"])
    best,stale = -1,0
    for epoch in range(1,cfg["epochs"]+1):
        start = time.perf_counter()
        model.train()
        model.model[:10].eval()
        losses = []
        order = rng.permutation(len(x))
        for j in range(0,len(x),cfg["batch"]):
            idx = order[j:j+cfg["batch"]]
            step = epoch-1+j/len(x)
            warm = cfg["warmup_epochs"]
            lr = cfg["lr"]*(0.1+0.9*step/warm if step<warm else
                             0.55+0.45*math.cos(math.pi*(step-warm)/(cfg["epochs"]-warm)))
            opt.param_groups[0]["lr"] = lr
            batch = x[torch.as_tensor(idx,device="cuda")].float()/255
            targets = np.concatenate([np.column_stack((np.full(len(labels[i]),n),labels[i])) for n,i in enumerate(idx)])
            for axis,col in ((3,2),(2,3)):
                if rng.random()<0.5:
                    batch = batch.flip(axis)
                    targets[:,col] = 1-targets[:,col]
            batch = (batch*rng.uniform(.85,1.15)).clamp_(0,1)
            t = torch.tensor(targets,device="cuda",dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            loss,_ = model(dict(img=batch,batch_idx=t[:,0],cls=t[:,1:2],bboxes=t[:,2:]))
            loss.sum().backward()
            torch.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach().cpu().numpy()/len(idx))
            if j==0 or j%400==0:
                print(epoch,j,losses[-1],flush=True)
        for k,v in model.model[:10].state_dict().items():
            if not torch.equal(frozen[k],v):
                raise ValueError("Frozen backbone drift "+k)
        row = dict(epoch=epoch,lr=lr,**dict(zip(["box","cls","dfl"],map(float,np.mean(losses,axis=0)))))
        metrics = {}
        if epoch%cfg["eval_every"]==0:
            preds = predict(model,val)
            metrics = coco_metrics(truth,preds)
            if metrics["map50_95"]>best:
                stale = 0
                best = metrics["map50_95"]
                tmp = weights.with_suffix(".tmp")
                torch.save(dict(state=model.state_dict(),epoch=epoch,metrics=metrics,config=cfg),tmp)
                tmp.replace(weights)
                np.savez_compressed(out/"best_predictions.npz",*preds)
            else:
                stale += 1
        row.update(seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        row.update(metrics)
        print(row,flush=True)
        with (out/"epochs.csv").open("a",newline="") as f:
            w = csv.DictWriter(f,fieldnames="epoch lr box cls dfl seconds peak_mib map50 map50_95 precision recall tp detections".split())
            if epoch==1:
                w.writeheader()
            w.writerow(row)
        if stale>=cfg["patience_checks"]:
            break
    if best<=0:
        raise ValueError("No positive validation AP")


def verify():
    model = make_model()
    saved = torch.load(weights,map_location="cpu",weights_only=True)
    if saved["config"]!=cfg:
        raise ValueError("Configuration changed")
    for k,v in model.state_dict().items():
        if v.dtype != saved["state"][k].dtype or (int(k.split(".")[1])<10 and not torch.equal(v.cpu(),saved["state"][k])):
            raise ValueError(k)
    model.load_state_dict(saved["state"],strict=True)
    val,truth,rows = load_data("SOURCE_VAL")
    preds = predict(model,val)
    with np.load(out/"best_predictions.npz") as data:
        if len(data.files)!=len(rows) or any(not np.array_equal(p,data[f"arr_{i}"]) for i,p in enumerate(preds)):
            raise ValueError("Reload predictions differ")
    metrics = coco_metrics(truth,preds)
    if metrics!=saved["metrics"]:
        raise ValueError("Reload metrics differ")
    report = dict(epoch=saved["epoch"],building=metrics,sha256=sha(weights.read_bytes()),
                  bytes=weights.stat().st_size,identical_prediction_arrays=len(rows),
                  frozen_backbone_verified=True,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    print(report,flush=True)
    (out/"verified.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    if "--verify" not in sys.argv:
        train()
    verify()
