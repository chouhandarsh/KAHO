"""Plot recorded image alignment discrepancies before each update."""
from pathlib import Path
import os,csv
os.environ["MPLCONFIGDIR"]=str(Path(".cache/matplotlib").resolve())
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

out=Path("results/continual_tta")
with (out/"replay.csv").open() as f:
    rows=list(csv.DictReader(f))
plt.rcParams.update({"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(1,3,figsize=(9,3.2),sharey=True,layout="constrained")
for ax,seed in zip(axes,dict.fromkeys(r["seed"] for r in rows)):
    panel=[r for r in rows if r["seed"]==seed]
    for key,label,color,style in [("frozen","Frozen replay","#b74114","--"),("adapted","Online TTA","#005b83","-")]:
        ax.plot([int(r["step"]) for r in panel],[float(r[key]) for r in panel],style,color=color,label=label,lw=2)
    ax.set(title=f"Seed {seed}",xlabel="Parent image step",xticks=[1,8,16,24],ylim=(0,50))
    ax.grid(axis="y",alpha=.25)
axes[0].set_ylabel("Image alignment loss")
axes[0].legend(frameon=False)
fig.suptitle("Hurricane Florence  /  Pre-update alignment discrepancy",fontweight="bold")
for ext in ["png","pdf"]:
    fig.savefig(out/f"alignment.{ext}",dpi=350)
