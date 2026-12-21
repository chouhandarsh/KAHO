"""One figure for the pilot. All plotted points come from the cached encoder vectors."""
import numpy as np


def plot(a, b, flood, scores, cfg, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    source = np.vstack((a, b))
    center = source.mean(axis=0)
    _, sv, vt = np.linalg.svd(source - center, full_matrices=False)
    components = vt[:2].copy()
    for pc in components:
        if pc[np.argmax(abs(pc))] < 0:
            pc *= -1
    explained = (sv[:2]**2 / (sv**2).sum()) * 100
    np.savez_compressed(out / "source_pca.npz", components=components, center=center, explained_pct=explained)
    ink, grey, grid = "#132c40", "#456176", "#dce6eb"
    colors = ["#0b7b74", "#cf5a18", "#345eb7"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
                         "axes.labelcolor": grey, "axes.edgecolor": grid,
                         "xtick.color": grey, "ytick.color": grey, "pdf.fonttype": 42,
                         "axes.spines.right": False, "axes.spines.top": False})
    fig = plt.figure(figsize=(13.8, 6.6), facecolor="white")
    fig.text(.055,.93,"KAHO    /    FROZEN BACKBONE STUDY", fontsize=10, weight="bold", color=colors[0])
    fig.text(.055,.857,"How similar are the Southern California and Florence images?", fontsize=20, weight="bold")
    fig.text(.055,.80, "Post-disaster xBD imagery   •   VisDrone YOLOv8s   •   One 896-dimensional vector per original image", fontsize=11, color=grey)
    p = fig.add_axes([.075,.215,.385,.405])
    q = fig.add_axes([.583,.215,.374,.405])
    for ax in (p,q):
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
    p.grid(color=grid, linewidth=.7)
    fig.text(.055,.717,"A    Image features", weight="bold", fontsize=14)
    fig.text(.53,.717,"B    Compatibility at equal sample sizes", weight="bold", fontsize=14)
    for x, label, c, marker in zip((a,b,flood),("CA group A","CA group B","Florence"),colors,["o","^","D"]):
        coords = (x - center) @ components.T
        p.scatter(*coords.T, label=f"{label}  ({len(x)})", color=c, marker=marker,
                  s=29 if marker != "D" else 34, alpha=.75, edgecolor="white", linewidth=.45)
    p.legend(loc="lower left", bbox_to_anchor=(-.065,1.02), ncol=3, frameon=False,
             handletextpad=.25,columnspacing=1.1, fontsize=9.5,borderaxespad=0)
    p.set_xlabel(f"PC 1  ({explained[0]:.1f}% of source variance)", labelpad=8)
    p.set_ylabel(f"PC 2  ({explained[1]:.1f}%)",labelpad=8)
    q.grid(axis="x", color=grid, linewidth=.8)
    q.spines["left"].set_visible(False)
    labels = ["A vs B", "A vs Florence", "B vs Florence"]
    y0=np.arange(2,-1,-1)
    q.set_yticks(y0, [f"{s:,}".replace(",","") for s in cfg["panel_seeds"]])
    q.set_ylabel("Sampling seed",labelpad=6)
    q.set_xlim(0,1)
    q.set_ylim(-.5,2.5)
    q.xaxis.set_major_locator(MultipleLocator(.2))
    q.set_xlabel("Compatibility K    •    higher means more similar",labelpad=8)
    handles=[]
    for i,(color,marker,name) in enumerate(zip(colors,["o","^","D"],labels)):
        handles.append(Line2D([],[],marker=marker,linestyle="none",color=color,markersize=7,label=name))
        y=y0+(.22-i*.22)
        q.scatter(scores[:,i], y, color=color, marker=marker, s=52, zorder=3)
        for val, yy in zip(scores[:,i], y):
            q.text(val+.022,yy,f"{val:.3f}",va="center",fontsize=9.5,color=ink)
    for yi in (.5,1.5):
        q.axhline(yi, color=grid, linewidth=.75)
    q.legend(handles=handles,loc="lower left",bbox_to_anchor=(-.13,1.02),ncol=3,frameon=False,
             handletextpad=.3,columnspacing=1.15,fontsize=9.5,borderaxespad=0)
    fig.add_artist(Line2D([.055,.957],[.092,.092],transform=fig.transFigure,color=grid,linewidth=1))
    fig.text(.055,.047,"PCA was fitted on the 300 California images only. Each K uses all 896 dimensions and 32 images per side. The same 32 Florence images appear in every comparison with Florence.", color=grey,fontsize=9)
    fig.savefig(out/"similarity.png",dpi=175)
    fig.savefig(out/"similarity.pdf")
    plt.close(fig)
