"""Paired validation intervals. No fitting or extrapolation."""
from pathlib import Path
import os,csv
import numpy as np
os.environ["MPLCONFIGDIR"]=str(Path(".cache/matplotlib").resolve())
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

out=Path("results/h1_validation")
with (out/"intervals.csv").open() as f:
    rows=list(csv.DictReader(f))
plt.rcParams.update({"pdf.fonttype":42,"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(1,2,figsize=(10.4,3.5),layout="constrained",sharey=True)
for ax,metric,title in zip(axes,["map50_95","map50"],["mAP50–95","mAP50"]):
    ax.axvline(0,ls="--",color="#667683",lw=1)
    for j,(base,label,color) in enumerate([("source","vs source","#006D77"),("own","vs own adapter","#B44417")]):
        subset=[r for r in rows if r["contrast"]==f"{metric}_vs_{base}_pp"]
        x,lo,hi=np.array([[float(r[k]) for k in ("mean","lo","hi")] for r in subset]).T
        ax.errorbar(x,np.array([1,0])+.11-.22*j,xerr=[x-lo,hi-x],fmt="os"[j],color=color,label=label,lw=1.8,capsize=4)
    ax.set(yticks=[1,0],yticklabels=["Santa Rosa → Midwest","Midwest → Santa Rosa"],ylim=(-.45,1.65),
           xlabel="Gain (percentage points)",title=title)
    ax.grid(axis="x",alpha=.15)
    ax.legend(frameon=False,ncol=2,loc="upper center",fontsize=9)
fig.suptitle("Validation transfers  /  Step 8, paired 95% bootstrap intervals",fontweight="bold")
for ext in ("pdf","png"):
    fig.savefig(out/f"validation_gain.{ext}",dpi=320)
