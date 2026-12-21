"""Measured strategy comparisons for the simulated replacement stream."""
from pathlib import Path
import csv,os
import numpy as np
os.environ["MPLCONFIGDIR"]=str(Path(".cache/matplotlib").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out=Path("results/replacement")
with (out/"cumulative.csv").open() as f:
    curves=list(csv.DictReader(f))
with (out/"means.csv").open() as f:
    means=list(csv.DictReader(f))
arms=["conventional","kaho","uninterrupted"]
labels=["Conventional","KAHO","Uninterrupted"]
colors=["#465769","#C24F17","#007C79"]
plt.rcParams.update({"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
def save(fig,name):
    for ext in ("png","pdf"):
        fig.savefig(out/f"{name}.{ext}",dpi=350)
    plt.close(fig)

x=np.arange(1,13)
fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout="constrained",height_ratios=[1.35,1])
for j,(metric,title) in enumerate([("map50","mAP50"),("map50_95","mAP50–95")]):
    data=[]
    for i,arm in enumerate(arms):
        a=np.array([[float(r[metric])*100 for r in curves if r["arm"]==arm and int(r["end"])==t] for t in x])
        if a.shape!=(12,3):
            raise ValueError("Incomplete curve")
        data.append(a)
        axes[0,j].plot(x,a.mean(1),color=colors[i],label=labels[i],marker=["o","s","^"][i],ms=4,
                       ls=["-","-","--"][i],lw=1.7)
    axes[0,j].set_title("Cumulative "+title,fontweight="bold")
    axes[0,j].set_ylabel("Pooled AP (%)")
    axes[0,j].set_ylim(bottom=0)
    axes[1,j].axhline(0,color="#7A8186",lw=.9)
    for i in (0,2):
        d=data[1]-data[i]
        axes[1,j].plot(x,d.mean(1),color=colors[i],label="vs "+labels[i],marker="o",ms=3)
        axes[1,j].fill_between(x,d.min(1),d.max(1),color=colors[i],alpha=.14)
    axes[1,j].set(xlabel="Parents observed",ylabel="KAHO difference (pp)")
    for ax in axes[:,j]:
        ax.grid(axis="y",alpha=.2)
        ax.set_xticks(x)
        ax.legend(frameon=False,fontsize=8,ncol=3,loc="best")
fig.suptitle("Florence replacement stream  /  Three donor orders, shading shows their range",fontweight="bold")
save(fig,"cumulative")

fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
for ax,(metric,title) in zip(axes,[("map50","mAP50"),("map50_95","mAP50–95")]):
    for i,arm in enumerate(arms):
        vals=[100*next(float(r[metric]) for r in means if r["arm"]==arm and r["window"]==w)
              for w in ("immediate","subsequent","pooled")]
        bars=ax.bar(np.arange(3)+(i-1)*.29,vals,width=.27,label=labels[i],color=colors[i])
        ax.bar_label(bars,fmt="%.2f",fontsize=7,padding=3)
    ax.set(xticks=np.arange(3),xticklabels=["First parent","Parents 2–12","All 12"],ylabel=title+" (%)")
    ax.set_ylim(0,ax.get_ylim()[1]*1.25)
    ax.legend(ncol=3,frameon=False,fontsize=8,loc="upper center")
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.2)
fig.suptitle("Building detection before each local update  /  Mean of three donor orders",fontweight="bold")
save(fig,"windows")
