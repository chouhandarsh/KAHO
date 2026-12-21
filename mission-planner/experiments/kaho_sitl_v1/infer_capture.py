"""Run the frozen building detector on aligned 512-square recorded sensor frames."""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
from PIL import Image

from common import DEFAULT_RUN, read_csv, read_json, repo_python, save_csv, save_json
from detector_smoke import overlay
from freeze import validate_lock


def main(run, capture):
    validate_lock(run)
    report = read_json(capture / "alignment.json")
    if report["clock"] != "Gazebo simulation time ns" or (report["image_width"],report["image_height"]) != (512,512):
        raise ValueError("Use the native 512-square sensor and a common clock")
    rows = [r for r in read_csv(capture/"frames.csv") if r["aligned"]=="True"]
    poses={int(r["sim_ns"]):r for r in read_csv(capture/"poses.csv")}
    if not rows or len(rows)!=report["aligned_frames"]:
        raise ValueError("Missing aligned frame set")
    out = capture/"detector"
    if out.exists():
        raise FileExistsError(out)
    images=[]
    for row in rows:
        stamp=int(row["pose_sim_ns"])
        lag=int(row["frame_sim_ns"])-stamp
        if (row["aircraft"] != report["aircraft"] or poses[stamp]["aircraft"]!=row["aircraft"]
                or lag != int(row["lag_ns"]) or abs(lag)>report["alignment_limit_ms"]*1e6
                or Path(row["frame"]).name!=row["frame"]):
            raise ValueError("Image/pose provenance check failed")
        with Image.open(capture/row["frame"]) as im:
            frame=np.asarray(im.convert("RGB"))
        if frame.shape!=(512,512,3) or hashlib.sha256(frame.tobytes()).hexdigest()!=row["sha256_rgb"]:
            raise ValueError("Image shape or decoded RGB hash mismatch")
        images.append(frame)

    repo_python(run)
    import torch
    from kaho_source import predict
    from kaho_tta import System
    model=System().requires_grad_(False)
    if model.base.names!={0:"building"}:
        raise ValueError("Invalid class map")
    batch=torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous().cuda()
    torch.cuda.synchronize()
    start=time.perf_counter()
    predictions=predict(model,batch)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    out.mkdir()
    results=[]
    for row,pred in zip(rows,predictions):
        results.append(dict(frame=row["frame"],frame_sim_ns=row["frame_sim_ns"],aircraft=row["aircraft"],
                            detections=len(pred),detections_at_025=int((pred[:,4]>=.25).sum())))
    save_csv(out/"detection_index.csv",results)
    np.savez_compressed(out/"predictions.npz",boxes=np.concatenate(predictions),counts=list(map(len,predictions)))
    for index in sorted({0,len(rows)-1}):
        overlay(images[index],predictions[index],[],out/f"overlay_{rows[index]['frame']}")
    save_json(out/"summary.json",dict(evidence="recorded camera inference, no labels scored", frames=len(rows),
              inference_wall_s=elapsed,gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
              gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),threshold=.25))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    parser.add_argument("capture",type=Path)
    args=parser.parse_args()
    main(args.run.resolve(),args.capture.resolve())
