"""Source detector, manifest loader and common single-class evaluation."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OMP_NUM_THREADS"] = "2"
import contextlib, copy, csv, hashlib, importlib, io, json, math, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torchvision
from PIL import Image

sys.path.insert(0, str(Path(".cache/metrics").resolve()))
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

cfg = json.loads(Path("configs/05_source.yaml").read_text())
out = Path("results/source_training")
weights = Path("checkpoints/source_building.pt")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def make_model():
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    pretrained, _ = importlib.import_module("03_similarity").load_visdrone()
    from ultralytics.nn.tasks import DetectionModel
    model = DetectionModel(copy.deepcopy(pretrained.yaml),nc=1,verbose=False)
    base = pretrained.state_dict()
    state = model.state_dict()
    replaced = {f"model.22.cv3.{i}.2.{k}" for i in range(3) for k in ("weight","bias")}
    if set(base) != set(state) or {k for k,v in state.items() if v.shape != base[k].shape} != replaced:
        raise ValueError("Unexpected YOLO architecture difference")
    model.load_state_dict({k:state[k] if k in replaced else base[k] for k in state},strict=True)
    model.names = {0:"building"}
    model.args = SimpleNamespace(box=7.5,cls=0.5,dfl=1.5)
    model.model[:10].requires_grad_(False)
    model.model[-1].dfl.requires_grad_(False)
    return model.cuda()


def load_data(role):
    path = Path("results/transfer/splits/tiles.csv")
    if sha(path.read_bytes()) != cfg["tiles_sha256"]:
        raise ValueError("Split manifest changed")
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["role"] == role]
    images = torch.empty((len(rows),3,512,512),dtype=torch.uint8,device="cuda")
    labels = []
    for i,r in enumerate(rows):
        if role in ("TRAIN","SOURCE_VAL") and not r["parent_id"].startswith("socal-fire_"):
            raise ValueError("Foreign source parent")
        with Image.open(r["image"]) as im:
            a = np.array(im)
        if sha(a.tobytes()) != r["rgb_sha256"]:
            raise ValueError(r["image"])
        images[i].copy_(torch.from_numpy(a).permute(2,0,1))
        if r["label"]:
            data = Path(r["label"]).read_bytes()
            if sha(data) != r["label_sha256"]:
                raise ValueError(r["label"])
            labels.append(np.array(data.split(),dtype=np.float32).reshape(-1,5))
    print(role,len(rows),"tiles",sum(map(len,labels)),"boxes",flush=True)
    return images,labels,rows


def coco_metrics(labels,preds,*,return_matches=False):
    gt = COCO()
    images = [{"id":i} for i in range(len(labels))]
    cats = [{"id":1,"name":"building"}]
    def dataset(items,truth):
        anns = []
        for i,boxes in enumerate(items):
            for row in boxes:
                if truth:
                    c,x,y,w,h = map(float,row)
                    x,y,w,h = (x-w/2)*512,(y-h/2)*512,w*512,h*512
                    score = 1.
                else:
                    x,y,x2,y2,score,c = map(float,row)
                    w,h = x2-x,y2-y
                if c != 0 or not np.isfinite([x,y,w,h,score]).all():
                    raise ValueError("Invalid detection or label")
                anns.append(dict(id=len(anns)+1,image_id=i,category_id=1,bbox=[x,y,w,h],
                                 area=w*h,score=score,iscrowd=0))
        return dict(images=images,categories=cats,annotations=anns)
    if len(preds)!=len(labels) or not sum(map(len,labels)):
        raise ValueError("Unscorable set")
    with contextlib.redirect_stdout(io.StringIO()):
        gt.dataset = dataset(labels,True)
        gt.createIndex()
        dt = COCO()
        dt.dataset = dataset(preds,False)
        dt.createIndex()
        ev = COCOeval(gt,dt,"bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    if return_matches:
        return ev.evalImgs[:len(labels)]
    tp = detected = 0
    for e in ev.evalImgs[:len(labels)]:
        if e is None:
            continue
        mask = (np.array(e["dtScores"]) >= cfg["pr_conf"]) & ~e["dtIgnore"][0]
        tp += int((e["dtMatches"][0,mask]>0).sum())
        detected += int(mask.sum())
    return dict(map50=float(ev.stats[1]),map50_95=float(ev.stats[0]),precision=tp/max(1,detected),
                recall=tp/sum(map(len,labels)),tp=tp,detections=detected)


@torch.inference_mode()
def predict(model,images):
    return predict_online(model,images)


@torch.no_grad()
def predict_online(model,images):
    """Keep cached YOLO grids usable by subsequent gradient-enabled passes."""
    model.eval()
    from ultralytics.utils.nms import non_max_suppression
    preds = []
    for x in images.split(cfg["batch"]):
        y = model(x.float()/255)[0]
        if not torch.isfinite(y).all():
            raise ValueError("Nonfinite predictions")
        boxes = non_max_suppression(y,cfg["conf"],cfg["nms"],nc=1,max_det=cfg["max_det"],max_time_img=10)
        for b in boxes:
            b[:,:4].clamp_(0,512)
            preds.append(b.cpu().numpy())
    return preds
