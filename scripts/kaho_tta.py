"""YOLOv8s port of the KAHO K1-K5 update and strict adapter transport."""
from kaho_source import make_model, weights, sha, cfg as source_cfg
import json, io, math, time
from pathlib import Path
import torch
from torch import nn

cfg = json.loads(Path("configs/06_tta.yaml").read_text())
out = Path("results/continual_tta")
root = Path("checkpoints/tta")
identity = sha(json.dumps(cfg,sort_keys=True).encode())


def source():
    if sha(weights.read_bytes()) != cfg["source_sha256"]:
        raise ValueError("Source checksum mismatch")
    base = make_model()
    state = torch.load(weights, weights_only=True, map_location="cpu")
    if state["config"] != source_cfg:
        raise ValueError("Source config mismatch")
    check_state(base.state_dict(),state["state"])
    base.load_state_dict(state["state"],strict=True)
    return base.eval().requires_grad_(False)


def check_state(expected, actual, exact=False):
    missing = sorted(expected.keys()-actual.keys())
    extra = sorted(actual.keys()-expected.keys())
    if missing or extra:
        raise ValueError(f"missing={missing} unexpected={extra}")
    for k,v in expected.items():
        t = actual[k]
        if not isinstance(t,torch.Tensor) or t.shape!=v.shape or t.dtype!=v.dtype or not torch.isfinite(t).all():
            raise ValueError("Invalid state "+k)
        if exact and not torch.equal(t.cpu(),v.cpu()):
            raise ValueError("State mismatch "+k)


class System(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = source()
        self.adapters = nn.ModuleDict()
        self.features = {}
        self.bypass = False
        torch.manual_seed(cfg["init_seed"])
        for k,c in zip(cfg["layers"],(128,256,512)):
            branch = nn.Sequential(nn.Conv2d(c,cfg["width"],1),nn.ReLU(),nn.Conv2d(cfg["width"],c,1))
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)
            self.adapters[str(k)] = branch.cuda()
            self.base.model[k].register_forward_hook(self.capture(str(k)))
        self.eval()

    def capture(self,key):
        def hook(module,args,x):
            z = x if self.bypass else x+self.adapters[key](x)
            self.features[key] = z
            return z
        return hook

    def forward(self,x):
        if any(m.training for m in self.modules()):
            raise RuntimeError("TTA uses eval mode even during gradient updates")
        return self.base(x)

    def observe(self,x):
        from ultralytics.utils.nms import non_max_suppression
        y = self(x)[0]
        if not torch.isfinite(y).all():
            raise ValueError("Invalid detector output")
        boxes = non_max_suppression(y.detach().clone(),cfg["object_conf"],source_cfg["nms"],
                                    max_det=source_cfg["max_det"],nc=1,max_time_img=10)
        features = {k:v.mean((2,3)) for k,v in self.features.items()}
        regions = []
        for i,b in enumerate(boxes):
            corners = (b[:,:4]/8).clamp(0,64)
            bounds = torch.cat((corners[:,:2].floor(),corners[:,2:].ceil()),1)
            for l,t,r,d in bounds.int().tolist():
                if l<r and t<d:
                    regions.append(self.features["4"][i,:,t:d,l:r].mean((1,2)))
        features["obj"] = torch.stack(regions) if regions else x.new_empty((0,128))
        return features


def quadratic(delta,precision):
    return ((delta@precision)*delta).sum(-1)*0.5


def statistics(features):
    stats = {}
    for k,x in features.items():
        if len(x)<2:
            raise ValueError("Insufficient reference samples "+k)
        a = x.double()
        cov = torch.cov(a.T)
        ridge = cov.max()/30
        L = torch.linalg.cholesky(cov+torch.eye(len(cov),device=a.device)*ridge)
        stats[k] = dict(mean=a.mean(0).float(),cov=cov.float(),ridge=ridge.item(),
                        precision=torch.cholesky_inverse(L).float(),count=len(x))
    return stats


class Online:
    def __init__(self,net,stats,ref):
        self.net,self.stats,self.ref = net,stats,ref
        self.means = {k:s["mean"].clone() for k,s in stats.items()}
        self.ema = 0.
        self.opt = torch.optim.SGD(net.adapters.parameters(),lr=cfg["lr"],momentum=cfg["momentum"])

    def step(self,x):
        self.opt.zero_grad(set_to_none=True)
        obs = self.net.observe(x)
        loss = {}
        for k,feat in obs.items():
            if not len(feat):
                continue
            new = self.means[k]+cfg["rho"]*(feat.mean(0)-self.means[k])
            self.means[k] = new.detach()
            loss[k] = quadratic(new-self.stats[k]["mean"],self.stats[k]["precision"])
        gl = sum(loss[str(k)] for k in cfg["layers"])
        fg = loss.get("obj",gl.new_zeros(()))
        total = gl+fg*0.0001
        if not torch.isfinite(total) or total.item()<0:
            raise ValueError("Bad alignment loss")
        g = gl.item()
        stat = g>2*cfg["skip_tau"]*self.ref
        moving = g/(self.ema+1e-7)>cfg["skip_beta"]
        update = (stat or moving) and total.item()>0
        norm = 0.
        if update:
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.net.adapters.parameters(),cfg["clip"],error_if_nonfinite=True).item()
            self.opt.step()
        row = dict(image_loss=g,object_loss=fg.item(),objects=len(obs["obj"]),ema_before=self.ema,
                   stat=stat,moving=moving,updated=update,grad_norm=norm)
        self.ema = cfg["ema_decay"]*self.ema+(1-cfg["ema_decay"])*g
        self.net.features.clear()
        return row


def encode_payload(net,mean,var,ids,seed,step,timestamp_ns):
    buf = io.BytesIO()
    torch.save(dict(schema=cfg["schema"],identity=identity,source=cfg["source_sha256"],
                    adapters={k:v.detach().cpu() for k,v in net.adapters.state_dict().items()},
                    mean=mean.cpu(),variance=var.cpu(),parents=ids,seed=seed,step=step,
                    timestamp_ns=timestamp_ns),buf)
    data = buf.getvalue()
    return (len(data)+40).to_bytes(8,"big")+bytes.fromhex(sha(data))+data


def decode_payload(data):
    if int.from_bytes(data[:8],"big")!=len(data) or data[8:40]!=bytes.fromhex(sha(data[40:])):
        raise ValueError("Corrupt or truncated payload")
    p = torch.load(io.BytesIO(data[40:]),map_location="cpu",weights_only=True)
    if set(p)!=set("schema identity source adapters mean variance parents seed step timestamp_ns".split()):
        raise ValueError("Invalid payload fields")
    if (p["schema"],p["identity"],p["source"])!=(cfg["schema"],identity,cfg["source_sha256"]):
        raise ValueError("Wrong source or configuration")
    if not cfg["min_samples"]<=len(set(p["parents"]))==len(p["parents"])<=cfg["window"]:
        raise ValueError("Invalid acquisition window")
    check_state({k:torch.empty(896,dtype=torch.float64) for k in ("mean","variance")},
                {k:p[k] for k in ("mean","variance")})
    if (p["variance"]<0).any():
        raise ValueError("Negative variance")
    return p


def restore(net,p):
    if (p["identity"],p["source"])!=(identity,cfg["source_sha256"]):
        raise ValueError("Incorrect source")
    check_state(net.adapters.state_dict(),p["adapters"])
    net.adapters.load_state_dict(p["adapters"],strict=True)
    check_state(net.adapters.state_dict(),p["adapters"],exact=True)
