"""Measure local handoff processing with the real bytes and one development image."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from common import DEFAULT_RUN, digest, read_csv, repo_python, save_csv, save_json
from detector_smoke import image_batch
from freeze import validate_lock
from h1 import SMOKE_DONORS, SMOKE_SEED


def main(run):
    validate_lock(run)
    repo_python(run)
    import torch
    from kaho_source import predict
    from kaho_tta import System, check_state, decode_payload, encode_payload, restore

    out=run/"handoff_processing"
    out.mkdir(exist_ok=True)
    source_rows=read_csv("results/h1_validation/tiles.csv")
    sample=next(r for r in source_rows if r["target"]=="midwest-flooding")
    x,_=image_batch([sample])
    donors=read_csv("results/h1/checkpoints.csv")
    emitter,receiver=System().requires_grad_(False),System().requires_grad_(False)
    measured=[]
    for domain in SMOKE_DONORS:
        row=next(r for r in donors if (r["domain"],int(r["seed"]),int(r["step"]))==(domain,SMOKE_SEED,8))
        payload=Path(row["payload"])
        if digest(payload)!=row["sha256"]:
            raise ValueError("Payload checksum changed")
        source=decode_payload(payload.read_bytes())
        restore(emitter,source)
        for repeat in range(6):
            torch.cuda.synchronize()
            a=perf_counter()
            wire=encode_payload(emitter,source["mean"],source["variance"],source["parents"],
                                source["seed"],source["step"],source["timestamp_ns"])
            torch.cuda.synchronize()
            b=perf_counter()
            recovered=decode_payload(wire)
            c=perf_counter()
            restore(receiver,recovered)
            torch.cuda.synchronize()
            d=perf_counter()
            detections=predict(receiver,x)
            torch.cuda.synchronize()
            e=perf_counter()
            check_state(emitter.adapters.state_dict(),receiver.adapters.state_dict(),exact=True)
            if repeat:
                measured.append(dict(donor=domain,repeat=repeat,bytes=len(wire),
                                     serialize_ms=1000*(b-a),verify_ms=1000*(c-b),load_ms=1000*(d-c),
                                     predict_one_frame_ms=1000*(e-d),local_total_ms=1000*(e-a),
                                     physical_transport_ms=None,ideal_1_mbps_ms=len(wire)*8/1000,
                                     detections=len(detections[0])))
    save_csv(out/"processing.csv",measured)
    keys=("serialize_ms","verify_ms","load_ms","predict_one_frame_ms","local_total_ms","ideal_1_mbps_ms")
    save_json(out/"summary.json",dict(repeats=len(measured),gpu=torch.cuda.get_device_name(),
              torch=str(torch.__version__),image=sample["file"],transport_measured=False,
              assumptions="ideal 1 Mbps serialization of bits only; no loss, contention or round trip",
              median={key:float(np.median([row[key] for row in measured])) for key in keys}))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,3.8))
    stages=keys[:4]
    ax.boxplot([[r[k] for r in measured] for k in stages])
    ax.set(xticks=[1,2,3,4],xticklabels=["Serialize","Verify","Load","First prediction"],
           ylabel="Local wall time (ms)",title="Adapter processing on one development image")
    fig.tight_layout()
    fig.savefig(out/"processing.png",dpi=170)
    plt.close(fig)
    print(out/"summary.json",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    main(parser.parse_args().run.resolve())
