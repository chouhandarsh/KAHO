import csv
import numpy as np
from pathlib import Path
out=Path("results/replacement")
with (out/"order.csv").open() as f:
    rows=list(csv.DictReader(f))
ids=list(dict.fromkeys(r["parent_id"] for r in rows))
records=[]
for file in sorted(out.glob("*.npz")):
    seed,arm=file.stem.split("_")
    with np.load(file) as data:
        for t,p in enumerate(ids,1):
            score=np.concatenate([data[f"arr_{i}"][:,4] for i,r in enumerate(rows) if r["parent_id"]==p])
            records.append(dict(seed=seed,arm=arm,step=t,parent=p,ap_candidates=len(score),
                                max_score=float(score.max()) if len(score) else None,
                                at_025=int((score>=.25).sum()),precision_defined=bool((score>=.25).any())))
with (out/"confidence.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
for arm in ("conventional","kaho","uninterrupted"):
    print(arm,[(t,sum(r["at_025"] for r in records if r["step"]==t and r["arm"]==arm)) for t in range(1,13)])
