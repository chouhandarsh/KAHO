"""Log-scale display preserves the small measured compatibility values."""
from pathlib import Path
import os,csv
import numpy as np
os.environ["MPLCONFIGDIR"]=str(Path(".cache/matplotlib").resolve())
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,colors,patches

out=Path("results/h1")
names={"hurricane-harvey-north":"Harvey N","hurricane-harvey-south":"Harvey S",
       "hurricane-matthew":"Matthew","hurricane-michael":"Michael","mexico-earthquake":"Mexico",
       "midwest-flooding":"Midwest","palu-tsunami":"Palu","santa-rosa-wildfire":"Santa Rosa"}
plt.rcParams.update({"pdf.fonttype":42,"font.size":10})
for key,title in [("K","Compatibility K"),("D","Symmetric KL divergence D")]:
    with (out/f"{key}_mean.csv").open() as f:
        rows=list(csv.DictReader(f))
    labels=[names[r["donor"]] for r in rows]
    a=np.array([[float(r[s["donor"]]) for s in rows] for r in rows])
    fig,ax=plt.subplots(figsize=(9.6,7.6),layout="constrained")
    norm=colors.LogNorm(vmin=1e-9 if key=="K" else a.min(),vmax=1 if key=="K" else a.max())
    im=ax.imshow(a,norm=norm,cmap="viridis" if key=="K" else "magma_r")
    for (i,j),v in np.ndenumerate(a):
        label=f"{v:.3f}" if key=="K" and v>=.001 else (f"{v:.1e}" if key=="K" else f"{v:,.0f}")
        bright=np.dot(im.cmap(norm(v))[:3],[.299,.587,.114])
        ax.text(j,i,label,ha="center",va="center",color="black" if bright>.53 else "white",fontsize=9)
        if i==j:
            ax.add_patch(patches.Rectangle((j-.47,i-.47),.94,.94,edgecolor="#ff713f",lw=2,fill=False))
    ax.set(xticks=range(8),yticks=range(8),yticklabels=labels,xlabel="Target grid  /  DESC_B",ylabel="Donor grid  /  ADAPT")
    ax.set_xticklabels(labels,rotation=30,ha="right")
    ax.set_title(title+"  ·  Step 8, mean of three orders",loc="left",pad=14,fontweight="bold")
    fig.colorbar(im,ax=ax,shrink=.78,label="Logarithmic color scale")
    fig.supxlabel("Outlined cells compare disjoint samples from the same grid. Scores are uncalibrated.",fontsize=10)
    for ext in ("png","pdf"):
        fig.savefig(out/f"{key}_heatmap.{ext}",dpi=320)
    plt.close(fig)
