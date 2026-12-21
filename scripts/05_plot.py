"""Plot recorded source validation values only. Requires verified checkpoint."""
import csv
import json
import os
from pathlib import Path
os.environ["MPLCONFIGDIR"] = str(Path(".cache/matplotlib").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

out = Path("results/source_training")
report = json.loads((out/"verified.json").read_text())
with (out/"epochs.csv").open() as f:
    rows = list(csv.DictReader(f))
valid = [r for r in rows if r["map50_95"]]
best = max(valid,key=lambda r:float(r["map50_95"]))
if int(best["epoch"]) != report["epoch"]:
    raise ValueError("Selection disagreement")
for k,v in report["building"].items():
    if float(best[k]) != v:
        raise ValueError(k)
plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
fig,axes = plt.subplots(1,2,figsize=(9.4,3.9),layout="constrained")
epochs = [int(r["epoch"]) for r in valid]
for ax,panel,title in zip(axes,[[("map50","AP50"),("map50_95","AP50–95")],
                                [("precision","Precision"),("recall","Recall")]],
                          ["Building detection","At confidence 0.25 and IoU 0.50"]):
    for (metric,name),color,marker in zip(panel,["#005B83","#B74114"],["o","s"]):
        ax.plot(epochs,[float(r[metric]) for r in valid],color=color,marker=marker,ms=4,label=name)
    ax.axvline(report["epoch"],color="#585860",ls="--",lw=1,label="Selected epoch")
    ax.set(ylim=(0,1),xticks=epochs,xlabel="Training epoch",title=title)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y",alpha=.23)
    ax.legend(frameon=False,loc="lower center",fontsize=8,ncol=3)
fig.suptitle("YOLOv8s  /  Southern California source validation",fontweight="bold")
for ext in ("png","pdf"):
    fig.savefig(out/f"validation.{ext}",dpi=350)
print("Epoch time sum",sum(float(r["seconds"]) for r in rows))
