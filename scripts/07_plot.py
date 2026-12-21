"""Publication plots for the fixed held-out handoff trial."""
import json,os
from pathlib import Path
import numpy as np
os.environ["MPLCONFIGDIR"]=str(Path(".cache/matplotlib").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

out=Path("results/knowledge_transfer")
s=json.loads((out/"summary.json").read_text())
ci=json.loads((out/"bootstrap.json").read_text())["percentile_95_pp"]
plt.rcParams.update({"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
                     "font.size":10,"axes.titleweight":"bold"})
def save(fig,name):
    for ext in ("png","pdf"):
        fig.savefig(out/f"{name}.{ext}",dpi=350)
    plt.close(fig)

colors=["#43546A","#087F80","#96A3B4","#C35B1C"]
fig,ax=plt.subplots(figsize=(10.8,4.4),layout="constrained")
metrics=["map50","map50_95","precision","recall"]
for i,(m,label) in enumerate(zip(["A","B","C_before","C_after"],["A   Source","B   Adapted","C   Before transfer","C   After transfer"])):
    bars=ax.bar(np.arange(4)+(i-1.5)*.213,[100*s["means"][m][k] for k in metrics],width=.20,label=label,color=colors[i])
    ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=8)
ax.set(xticks=np.arange(4),xticklabels=["mAP50","mAP50–95","Precision","Recall"],ylim=(0,100))
ax.yaxis.set_major_formatter(PercentFormatter())
ax.set_title("Building detection on Hurricane Florence  /  Mean of three adaptation orders",loc="left",pad=12)
ax.set_axisbelow(True)
ax.grid(axis="y",alpha=.2)
ax.legend(ncol=4,frameon=False,loc="upper center")
save(fig,"accuracy")

fig,ax=plt.subplots(figsize=(7,2.7),layout="constrained")
for y,(key,label) in enumerate([("map50_95","mAP50–95"),("map50","mAP50")]):
    v=s["mean_pp"][key+"_adapt_pp"]
    lo,hi=ci[key]
    ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt="o",color=colors[1],capsize=5,lw=2)
    ax.text(hi+.08,y,f"{v:+.2f}  [{lo:.2f}, {hi:.2f}]",va="center",fontsize=9)
ax.axvline(0,ls="--",color=colors[0])
ax.set(yticks=[0,1],yticklabels=["mAP50–95","mAP50"],xlim=(-.15,5.15),ylim=(-.6,1.6),
       xlabel="Change in percentage points")
ax.set_title("Adaptation gain  /  Paired 95% bootstrap intervals",loc="left")
save(fig,"gain")

fig,ax=plt.subplots(figsize=(7.7,2.7),layout="constrained")
sizes=s["sizes"]
values=[sizes["payload_bytes"],sizes["full_bytes"]]
bars=ax.barh([0,1],np.array(values)/1e6,height=.47,color=[colors[3],colors[0]])
ax.bar_label(bars,labels=[f"{n:,} bytes" for n in values],padding=4,fontsize=9)
ax.set(yticks=[0,1],yticklabels=["KAHO payload","Full adapted state"],xlim=(0,63),xlabel="Serialized size (decimal MB)")
ax.set_title(f"Transfer size  /  Full state is {values[1]/values[0]:.1f} times larger",loc="left")
save(fig,"size")
