"""Publication plots from the saved Phase 1 records."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

CATEGORIES = ("low", "medium", "high", "mixed", "clustered")
COLORS = dict(zip(CATEGORIES, ("#0072B2", "#009E73", "#D55E00", "#8F4A8F", "#795B14")))
UAV_COLORS = ["#0072B2", "#D55E00", "#008867", "#965D9C", "#735B16", "#465D8A", "#82342E", "#407E38"]
ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.axisbelow":True, "pdf.fonttype":42,
                     "savefig.facecolor":"white"})


def rows(root, name):
    with (root / "raw" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, root, name):
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(folder / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def draw_grids(ax, grids, c, marks=False):
    for g in grids:
        x0,y0,x1,y1 = (float(g[k]) for k in ("x0","y0","x1","y1"))
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec="#42474C",lw=.7,zorder=2))
        if marks:
            ax.text(x0+.04*(x1-x0),y1-.07*(y1-y0),f"Grid {g['grid']}", fontsize=8, va="top",
                    bbox={"facecolor":"white","edgecolor":"none","alpha":.85,"pad":1.5})
    ax.scatter(*c["base_m"], marker="*", c="#171C25", ec="white", lw=.65, s=100,zorder=8)
    ax.set(xlabel="Easting (m)",ylabel="Northing (m)",xlim=(0,c["region_m"][0]),
           ylim=(0,c["region_m"][1]),aspect="equal")


def density(root, c, gs):
    names = ("deterministic", "low_00", "medium_00", "high_00", "mixed_00", "clustered_00")
    buildings = defaultdict(list)
    for b in rows(root,"buildings"):
        if b["scenario"] in names:
            buildings[b["scenario"]].append((float(b["x_m"]),float(b["y_m"])))
    seen_scenarios = {g["scenario"] for g in gs}
    names = [n for n in names if n in seen_scenarios]
    fig, axes = plt.subplots(2,3,figsize=(10.5,7.1),layout="constrained")
    x = np.linspace(0,c["region_m"][0],21)
    y = np.linspace(0,c["region_m"][1],21)
    area = (x[1]-x[0])*(y[1]-y[0])
    counts = []
    for n in names:
        pts = np.asarray(buildings[n]).reshape(-1,2)
        counts.append(np.histogram2d(pts[:,0],pts[:,1],bins=(x,y))[0]*1e6/area)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for ax,n,k in zip(axes.flat,names,counts):
        obj = ax.pcolormesh(x,y,k.T,vmin=0,vmax=max(1.,max(k.max() for k in counts)),cmap="YlGnBu")
        draw_grids(ax,[g for g in gs if g["scenario"]==n],c)
        ax.set_title("Deterministic" if n=="deterministic" else n[:-3].title()+" · seed 0")
    bar = fig.colorbar(obj,ax=list(axes.flat)[:len(names)],shrink=.70,label="Buildings per km²")
    bar.solids.set_rasterized(False)
    save(fig,root,"01_building_density")


def assignments(root,c,gs,scenario):
    routes = rows(root,"route_trials")
    options = (("g5_grid_assignment",int(scenario["predicted_active"] or 0),"G5 grid allocation"),
               ("best_static_budget",int(scenario["route_min_active"] or scenario["last_tested_budget"]),
                "Minimum feasible allocation" if scenario["route_min_active"] else "Best available partial allocation"))
    select = []
    for method, number, _ in options:
        select.append([r for r in routes if r["scenario"]=="deterministic"
                       and r["policy"]==method and int(r["available"])==number])
    ids = {r["route_id"] for group in select for r in group}
    trace = {}
    with gzip.open(root/"raw"/"waypoints.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            val = json.loads(line)
            if val["scenario"] == "deterministic" and val["route_id"] in ids:
                trace[val["route_id"]] = val
            if len(trace)==len(ids):
                break
    fig,axes = plt.subplots(1,2,figsize=(10.2,5.1),layout="constrained")
    for ax,group,(_,number,title) in zip(axes,select,options,strict=True):
        draw_grids(ax,[g for g in gs if g["scenario"]=="deterministic"],c,marks=True)
        for i,r in enumerate(group):
            color = UAV_COLORS[i % len(UAV_COLORS)]
            item = trace[r["route_id"]]
            point = c["base_m"]
            for j,s in enumerate(item["executed"]):
                style = "--" if s["leg_kind"] in {"outbound","return","early_return"} else "-"
                target = s["end"]
                ax.plot([point[0],target[0]],[point[1],target[1]],style,lw=.65,alpha=.80,color=color,
                        label=f"UAV {i+1}" if j==0 else None)
                point = target
            if r["executed_abort"]:
                # Mark the endpoint at which the planned route was stopped.
                legs = item["executed"]
                point = (legs[-2]["end"] if len(legs)>1 and legs[-1]["leg_kind"]=="early_return"
                         else legs[-1]["end"] if legs else c["base_m"])
                ax.scatter(*point,marker="x",s=42,lw=1.5,color=color,zorder=7)
        ax.set_title(f"{title} · {number} UAVs" if number else f"{title} · infeasible")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower center",bbox_to_anchor=(.5,-.245),fontsize=7.7,ncols=4,frameon=False)
    fig.suptitle("Dashed lines show base travel. Crosses mark early turns back to base.", fontsize=9)
    save(fig,root,"02_routes_and_assignments")


def workload(root, gs):
    data = [g for g in gs if g["category"] in CATEGORIES] or [g for g in gs if g["scenario"]=="deterministic"]
    limit = max(float(x["observed_wu"]) for x in data)*1.03
    fig, axes = plt.subplots(1,2,figsize=(10.6,4.3),layout="constrained")
    for ax,field,title in zip(axes,("g2_wu","corrected_wu"),("Manuscript G2","G2 plus overhead")):
        for cat,color in (*COLORS.items(), ("deterministic","#576570")):
            used = [r for r in data if r["category"]==cat]
            if not used:
                continue
            ax.scatter([float(r[field]) for r in used],[float(r["observed_wu"]) for r in used],
                       s=10,alpha=.70,color=color,label=cat.title(),lw=0)
        ax.plot([0,limit],[0,limit],color=".45",ls="--",lw=.85)
        ax.set(xlabel="Estimated grid workload (WU)", ylabel="Waypoint workload (WU)", title=title,
               xlim=(0,limit),ylim=(0,limit))
        ax.grid(alpha=.15)
    axes[0].legend(frameon=False,fontsize=8)
    save(fig,root,"03_estimated_vs_observed_workload")


def active_count(root,data):
    fig,axes = plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    comparable = [r for r in data if r["route_min_active"] and r["predicted_active"]]
    if not comparable:
        for ax in axes:
            ax.text(.5,.5,"No jointly finite fleet estimates",ha="center",va="center",transform=ax.transAxes)
            ax.set_axis_off()
        save(fig,root,"04_predicted_vs_feasible_fleet")
        return
    high = max(int(r["route_min_active"]) for r in comparable)+1
    lower = min(int(r["predicted_active"]) for r in comparable)-1
    for ax,field,title in zip(axes,("predicted_active","corrected_active"),("Manuscript G5","G5 with overhead estimate")):
        counts = Counter((int(r[field]),int(r["route_min_active"])) for r in comparable if r[field])
        ax.plot([lower,high],[lower,high],ls="--",lw=.85,color=".42")
        for (a,b),n in counts.items():
            ax.scatter(a,b,s=95+7*n,c="#0072B2" if a==b else "#B3513D",alpha=.82,edgecolor="white",linewidth=.5)
            ax.text(a,b,str(n),color="white",ha="center",va="center",fontsize=7.5)
        ax.set(xlabel="Analytical fleet size",ylabel="Exact route-class minimum",title=title,
               xlim=(lower,high),ylim=(lower,high),aspect="equal")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.15)
    save(fig,root,"04_predicted_vs_feasible_fleet")


def completion(root,data):
    category = {r["scenario"]:r["category"] for r in data}
    trials = defaultdict(dict)
    for r in rows(root,"fleet_trials"):
        if r["scenario"] in category and r["policy"]=="best_static_budget":
            trials[r["scenario"]][int(r["available"])] = r
    last_budget = max(max(t) for t in trials.values())
    fig,axes = plt.subplots(1,2,figsize=(10.5,4.0),layout="constrained",sharex=True)
    for cat,color in (*COLORS.items(), ("deterministic","#576570")):
        worlds = [trials[s] for s in category if category[s]==cat]
        if not worlds:
            continue
        budgets, coverage, feasible = [], [], []
        for k in range(last_budget+1):
            comparable = []
            for world in worlds:
                last = world[max(world)]
                # A witnessed full-cover flight remains available when a
                # larger budget can leave its additional aircraft idle.
                measured = world.get(k, last if k>max(world) and last["feasible"]=="True" else None)
                if measured is not None:
                    comparable.append(measured)
            if len(comparable)!=len(worlds):
                continue
            budgets.append(k)
            coverage.append(np.mean([float(r["completed_workload_pct"]) for r in comparable]))
            feasible.append(100*np.mean([r["feasible"]=="True" for r in comparable]))
        for ax,y in zip(axes,(coverage,feasible)):
            ax.plot(budgets,y,color=color,marker="o",linewidth=1.4,markersize=3.1,label=cat.title())
    for ax,title in zip(axes,("Mean workload completed (%)","Fully feasible missions (%)")):
        ax.set(xlabel="Available active UAVs",ylabel=title,ylim=(-3,103))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False,fontsize=8,loc="lower right")
    save(fig,root,"05_completion_vs_fleet_size")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    root = parser.parse_args().out
    meta = json.loads((root/"raw"/"run_metadata.json").read_text(encoding="utf-8"))
    grids = rows(root,"grids")
    all_scenarios = rows(root,"scenarios")
    scenarios = [s for s in all_scenarios if s["category"] in CATEGORIES] or [
        s for s in all_scenarios if s["scenario"]=="deterministic"]
    density(root,meta["config"],grids)
    assignments(root,meta["config"],grids,next(r for r in all_scenarios if r["scenario"]=="deterministic"))
    workload(root,grids)
    active_count(root,scenarios)
    completion(root,scenarios)
    print("Wrote five PDF and five 600 DPI PNG figures")


if __name__ == "__main__":
    main()
