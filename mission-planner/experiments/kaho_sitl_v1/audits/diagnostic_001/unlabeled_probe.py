"""Measure deployment-available target probe signals without loading TEST images or labels."""
import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from audit_common import OUT, SEEDS, protect, read_csv, repo_python, save_csv, save_json


def main():
    protect()
    repo_python(OUT)
    import torch
    from kaho_tta import System, check_state, decode_payload, identity, quadratic, restore

    dev = read_csv("results/h1/locked_parents.csv")
    probe = {
        target: [r for r in dev if (r["domain"],r["split"])==(target,"DESC_B")]
        for target in sorted({r["domain"] for r in dev if r["target"]=="test"})
    }
    ledger = {r["parent_id"]:r for r in read_csv("audit/xbd/parents.csv")}
    pixels = {r["parent_id"]:r for r in read_csv("results/h1_audit/pixels.csv")}
    net = System().requires_grad_(False)
    source = torch.load("checkpoints/tta/source_stats.pt", weights_only=True, map_location="cuda")
    if source["identity"] != identity:
        raise ValueError("Incorrect reference statistics")
    layers = ("4","6","9")
    adapters = {}
    for row in read_csv("results/h1/checkpoints.csv"):
        if int(row["step"]) != 8:
            continue
        packet = Path(row["payload"]).read_bytes()
        if hashlib.sha256(packet).hexdigest()!=row["sha256"]:
            raise ValueError("Probe checkpoint mismatch")
        adapters[row["domain"],int(row["seed"])] = decode_payload(packet)
    initial={key:v.detach().clone() for key,v in net.adapters.state_dict().items()}
    frozen={key:v.detach().clone() for key,v in net.base.state_dict().items()}
    results=[]
    for target,items in probe.items():
        if len(items)!=8:
            raise ValueError("Expected eight predecision unlabeled parent images")
        frames=[]
        for row in items:
            pid=row["parent_id"]
            with Image.open(ledger[pid]["post_image"]) as im:
                rgb=np.asarray(im.convert("RGB"))
            if hashlib.sha256(rgb.tobytes()).hexdigest()!=row["post_rgb_sha256"]:
                raise ValueError("Probe RGB hash mismatch")
            parts=[rgb[i:i+512,j:j+512] for i in (0,512) for j in (0,512)]
            for k,part in enumerate(parts):
                if hashlib.sha256(part.tobytes()).hexdigest()!=pixels[pid][f"tile{k}"]:
                    raise ValueError("Probe tile hash mismatch")
            frames.extend(parts)
        x=torch.from_numpy(np.stack(frames)).permute(0,3,1,2).contiguous().cuda()
        for (candidate,seed) in [("source",0),*adapters]:
            if seed:
                restore(net,adapters[candidate,seed])
            else:
                net.adapters.load_state_dict(initial,strict=True)
            t0=perf_counter()
            feats={k:[] for k in layers}
            counts=[]
            with torch.no_grad():
                for batch in x.split(4):
                    v=net.observe(batch.float()/255)
                    counts.append(len(v["obj"]))
                    for k in layers:
                        feats[k].append(v[k])
                distances={}
                for k in layers:
                    center=torch.cat(feats[k]).mean(0)
                    ref=source["stats"][k]
                    distances[k]=float(quadratic(center-ref["mean"],ref["precision"]).item())
            elapsed=perf_counter()-t0
            total=sum(distances.values())
            if any(value<0 or not math.isfinite(value) for value in distances.values()):
                raise ValueError("Invalid fixed-reference alignment residual")
            results.append(dict(target=target,model=candidate,seed=seed,probe_parents=8,probe_tiles=32,
                                discrepancy=total,stride8=distances["4"],stride16=distances["6"],stride32=distances["9"],
                                confident_foreground=sum(counts),foreground_batches=sum(c>0 for c in counts),
                                elapsed_s=elapsed))
        check_state(frozen,net.base.state_dict(),exact=True)
        save_csv(OUT/"unlabeled_probe.csv",results)
        print(f"{target}: predecision probe evaluated with all 25 model states",flush=True)
    save_json(OUT/"unlabeled_probe_config.json",dict(
        inputs="only audited DESC_B original RGB images; eight each across the six target grids",
        signal="single pooled target mean, same fixed source quadratic per feature level, summed",
        second_signal="number of region features from the original 0.50 foreground detector cutoff",
        feature_extraction="candidate adapters active, source frozen, no adaptation",
        measured_model_blocks=len(results),ground_truth_opened=False))


if __name__=="__main__":
    main()
