"""Frozen feature replay in the same parent orders. No fit or target labels."""
from kaho_tta import cfg,root,out,quadratic,decode_payload,identity
from kaho_source import sha
from kaho_similarity import describe
import torch,numpy as np
import csv,json


def main():
    ref = torch.load(root/"source_stats.pt",map_location="cpu",weights_only=True)
    if ref["identity"]!=identity:
        raise ValueError("Reference changed")
    with np.load(out/"adapt_h0.npz") as data:
        desc = dict(zip(data["ids"].tolist(),data["features"]))
    summaries = json.loads((out/"summary.json").read_text())
    metrics,curves = [],[]
    for seed in cfg["seeds"]:
        with (out/f"steps_{seed}.csv").open() as f:
            rows = list(csv.DictReader(f))
        if len(rows)!=24 or {r["parent"] for r in rows}!=set(desc):
            raise ValueError("Incorrect order coverage")
        means = {k:s["mean"] for k,s in ref["stats"].items()}
        ratios,used = [],[]
        for step,r in enumerate(rows,1):
            gl = 0.
            parts = torch.from_numpy(desc[r["parent"]]).split([128,256,512])
            for layer,z in zip(cfg["layers"],parts):
                k = str(layer)
                s = ref["stats"][k]
                means[k] = means[k]+cfg["rho"]*(z-means[k])
                gl += quadratic(means[k]-s["mean"],s["precision"]).item()
            actual = float(r["image_loss"])
            if step==1 and abs(gl-actual)>1e-4:
                raise ValueError("Frozen replay diverged before first update")
            curves.append(dict(seed=seed,step=step,frozen=gl,adapted=actual))
            ratios.append(actual/(float(r["ema_before"])+1e-7))
            if r["updated"]=="True":
                used.append(r["parent"])
            if step in cfg["checkpoints"]:
                raw = (root/f"adapter_{seed}_{step}.kaho").read_bytes()
                record = next(s for s in summaries if s["seed"]==seed and s["step"]==step)
                if sha(raw)!=record["sha256"]:
                    raise ValueError("Package hash")
                p = decode_payload(raw)
                window = used[-cfg["window"]:]
                if p["parents"]!=window:
                    raise ValueError("Contributors")
                mu,var = describe([desc[i] for i in window])
                np.testing.assert_array_equal(mu,p["mean"].numpy())
                np.testing.assert_array_equal(var,p["variance"].numpy())
        metrics.append(dict(seed=seed,last_frozen=gl,last_adapted=actual,min_trigger_ratio=min(ratios),
                            clipped_steps=sum(float(r["grad_norm"])>cfg["clip"] for r in rows),
                            last_ema_before=float(rows[-1]["ema_before"])))
    print(metrics)
    (out/"diagnostics.json").write_text(json.dumps(metrics,indent=2))
    with (out/"replay.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(curves[0]))
        w.writeheader()
        w.writerows(curves)


if __name__=="__main__":
    main()
