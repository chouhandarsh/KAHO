"""Render Phase 0 figures directly from saved event logs and geometry."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PALETTE=("#0072B2","#D55E00","#008368","#89558A","#8C6400","#344D77","#843E31")
STATES={"AVAILABLE":"#C3C8D1","DEPLOYING":"#3684B4","SURVEYING":"#138169",
        "HANDOFF_PENDING":"#81518A","RETURNING":"#B75C2F","BATTERY_SERVICE":"#E2BC50",
        "READY_FOR_REDEPLOYMENT":"#DEDDE6"}
plt.rcParams.update({"font.family":"DejaVu Serif","font.size":9,"pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.axisbelow":True,"savefig.facecolor":"white"})


def export(root,fig,name):
    directory=root/"figures"
    directory.mkdir(exist_ok=True)
    fig.savefig(directory/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(directory/f"{name}.png",dpi=600,bbox_inches="tight")
    plt.close(fig)


def load(root):
    geometry=json.loads((root/"raw/default_00_geometry.json").read_text(encoding="utf-8"))
    with gzip.open(root/"events/default_00.jsonl.gz","rt",encoding="utf-8") as f:
        events=[json.loads(line) for line in f]
    with (root/"raw/missions.csv").open(newline="",encoding="utf-8") as f:
        measurements=list(csv.DictReader(f))
    representative=next(r for r in measurements if r["setting"]=="default" and r["seed"]=="0")
    horizon=max(float(representative["all_recovered_s"]),float(representative["completion_s"] or
                                                             representative["deadline_s"]))
    return geometry,events,measurements,horizon


def geography(root,geo,events):
    c=geo["config"]
    fig,ax=plt.subplots(figsize=(6.7,5.7),layout="constrained")
    points=np.asarray([b["point"] for b in geo["buildings"]]).reshape(-1,2)
    ax.scatter(points[:,0],points[:,1],s=1,alpha=.28,c="#555C61",label="Synthetic building")
    for g in geo["grids"]:
        x0,y0,x1,y1=g["bounds"]
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,lw=.8,ec=".4"))
        ax.text(x0+(x1-x0)*.035,y1-(y1-y0)*.05,f"Grid {g['id']}",va="top",
                bbox={"facecolor":"white","edgecolor":"none","alpha":.75,"pad":2})
    movements=defaultdict(list)
    pending={}
    for e in events:
        if e["event"]=="op_start":
            pending[e["uav"]]=e
        elif e["event"]=="op_end":
            start=pending.pop(e["uav"])
            a=[start["x_m"],start["y_m"]]
            b=[e["x_m"],e["y_m"]]
            if a!=b:
                movements[e["grid"],e["kind"] in {"outbound","return"}].append([a,b])
    for (grid,base_leg),lines in movements.items():
        ax.add_collection(LineCollection(lines,colors=PALETTE[(grid-1)%len(PALETTE)],
            lw=.55 if base_leg else 1,linestyles="--" if base_leg else "-",alpha=.45 if base_leg else .78))
    ax.scatter(*c["base_m"],marker="*",s=100,c="#171C25",edgecolors="white",linewidths=.6,zorder=10,label="Base")
    ax.set(xlabel="Easting (m)",ylabel="Northing (m)",aspect="equal",
           xlim=(0,c["area_m"][0]),ylim=(0,c["area_m"][1]),
           title="Executed routes on the default map · seed 0")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,-.19),ncols=2,frameon=False)
    export(root,fig,"01_geography_and_routes")


def energy(root,geo,events,horizon):
    fig,ax=plt.subplots(figsize=(8.6,3.8),layout="constrained")
    xy=defaultdict(list)
    for e in events:
        if e["uav"] is None or e["time_s"]>horizon:
            continue
        vals=xy[e["uav"]]
        if e["event"] in {"swap_done","charge_done"} and vals:
            vals.append((e["time_s"]/60,vals[-1][1]))
        if e["event"] in {"state","op_start","op_end","swap_done","charge_done"}:
            vals.append((e["time_s"]/60,e["battery_j"]/3600))
    for u,values in sorted(xy.items()):
        values.append((horizon/60,values[-1][1]))
        t,v=zip(*values)
        ax.plot(t,v,lw=1.0,c=PALETTE[(u-1)%len(PALETTE)],label=f"UAV {u}")
    c=geo["config"]
    reserve=c["safety_fraction"]*c["endurance_s"]*c["power_w"]["survey"]/3600
    ax.axhline(reserve,lw=.8,color=".35",ls="--",label="Landing reserve")
    ax.set(xlabel="Mission time (min)",ylabel="Pack energy (Wh)",xlim=(0,horizon/60))
    ax.grid(axis="y",alpha=.18)
    ax.legend(ncols=4,fontsize=8,frameon=False,loc="upper center",bbox_to_anchor=(.5,1.23))
    export(root,fig,"02_battery_energy")


def activity(root,events,horizon):
    fig,ax=plt.subplots(figsize=(8.6,3.5),layout="constrained")
    by_uav=defaultdict(list)
    for e in events:
        if e["event"]=="state" and e["time_s"]<=horizon:
            by_uav[e["uav"]].append(e)
    used=set()
    for u,rows in sorted(by_uav.items()):
        for i,e in enumerate(rows):
            end=rows[i+1]["time_s"] if i+1<len(rows) else horizon
            if end>e["time_s"]:
                used.add(e["state"])
                ax.barh(u,(end-e["time_s"])/60,left=e["time_s"]/60,color=STATES[e["state"]],height=.65)
    names={"AVAILABLE":"Initially ready","DEPLOYING":"Deploying","SURVEYING":"Survey route","RETURNING":"Returning",
           "BATTERY_SERVICE":"Queue or service","READY_FOR_REDEPLOYMENT":"Ready after service","HANDOFF_PENDING":"Handoff pending"}
    ax.legend(handles=[Patch(facecolor=STATES[s],label=names[s]) for s in STATES if s in used],
              loc="upper center",bbox_to_anchor=(.5,1.23),ncols=3,frameon=False,fontsize=8)
    ax.set(xlabel="Mission time (min)",ylabel="Physical UAV",yticks=list(sorted(by_uav)),xlim=(0,horizon/60))
    ax.invert_yaxis()
    export(root,fig,"03_uav_activity")


def availability(root,events,horizon):
    fig,ax=plt.subplots(figsize=(8.5,3.7),layout="constrained")
    state={}
    points=[]
    modes=({"DEPLOYING","SURVEYING"},{"AVAILABLE","READY_FOR_REDEPLOYMENT"},
           {"RETURNING","BATTERY_SERVICE","HANDOFF_PENDING"})
    for e in events:
        if e["event"]=="state" and e["time_s"]<=horizon:
            state[e["uav"]]=e["state"]
            values=[sum(v in group for v in state.values()) for group in modes]
            point=(e["time_s"]/60,*values)
            if points and points[-1][0]==point[0]:
                points[-1]=point
            else:
                points.append(point)
    points.append((horizon/60,*points[-1][1:]))
    x,*ys=zip(*points)
    for y,label,color in zip(ys,("Deployed survey positions","Available at base","Returning or servicing"),PALETTE):
        ax.step(x,y,where="post",lw=1.4,color=color,label=label)
    ax.set(xlabel="Mission time (min)",ylabel="Physical UAVs",xlim=(0,horizon/60))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False,ncols=3,fontsize=8,loc="upper center",bbox_to_anchor=(.5,1.16))
    ax.grid(axis="y",alpha=.18)
    export(root,fig,"04_active_and_available")


def workload(root,geo,events,horizon,measurements):
    fig,ax=plt.subplots(figsize=(8.5,3.7),layout="constrained")
    c=geo["config"]
    speed=c["survey_speed_mps"]
    stride=c["camera_footprint_m"][0]*(1-c["cross_overlap"])
    per_grid=defaultdict(float)
    for cell in geo["cells"]:
        per_grid[cell["grid"]]+=cell["area_m2"]/(speed*stride)
    for building in geo["buildings"]:
        if building["followup"]:
            x,y=building["point"]
            for grid in geo["grids"]:
                x0,y0,x1,y1=grid["bounds"]
                if x0<=x<x1 and y0<=y<y1:
                    per_grid[grid["id"]]+=c["observation_dwell_s"]
                    break
    total=sum(per_grid.values())
    measured=next(r for r in measurements if r["setting"]=="default" and r["seed"]=="0")
    assert abs(total-float(measured["total_workload_wu"]))<1e-7
    series={g:[(0,v)] for g,v in per_grid.items()}
    overall=[(0,total)]
    for e in events:
        if e["event"]=="task_done":
            t=e["time_s"]/60
            if t<=horizon/60:
                series[e["grid"]].append((t,e["grid_remaining_wu"]))
                total=max(0.,total-e["weight_wu"])
                overall.append((t,total))
    for g,values in sorted(series.items()):
        values.append((horizon/60,values[-1][1]))
        ax.step(*zip(*values),where="post",lw=1.,c=PALETTE[(g-1)%len(PALETTE)],label=f"Grid {g}")
    overall.append((horizon/60,overall[-1][1]))
    ax.step(*zip(*overall),where="post",lw=1.45,color="#22252E",label="Mission total")
    ax.set(xlabel="Mission time (min)",ylabel="Unfinished work (WU)",xlim=(0,horizon/60))
    ax.grid(axis="y",alpha=.2)
    ax.legend(frameon=False,ncols=3,fontsize=8)
    export(root,fig,"05_remaining_work")


def replacements(root,rows):
    fig,axes=plt.subplots(1,2,figsize=(8.7,3.7),layout="constrained",sharex=True)
    labels={"low_work":"Low uniform","default":"Medium uniform","high_work":"High uniform",
            "mixed":"Mixed","clustered":"Clustered"}
    for (setting,label),color in zip(labels.items(),PALETTE):
        data=[r for r in rows if r["setting"]==setting]
        for ax,field in zip(axes,("replacement_requests","replacement_events")):
            if data:
                ax.scatter([float(r["total_workload_wu"]) for r in data],
                           [int(r[field]) for r in data],
                           s=18,alpha=.68,color=color,linewidths=0,label=label)
    for ax,title in zip(axes,("Requests after retirement","Replacement sorties launched")):
        ax.set(xlabel="Initial task workload (WU)",ylabel=title)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(alpha=.16)
    if all(int(r["replacement_events"])==8 for r in rows if r["setting"] in labels):
        axes[1].set_ylim(7.,9.)
    handles,names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,frameon=False,fontsize=8,ncols=3,loc="outside upper center")
    export(root,fig,"06_replacements_vs_workload")


def fleet(root,rows):
    grouped=defaultdict(list)
    for r in rows:
        if r["setting"] in {"fleet_04","fleet_05","default","fleet_07"}:
            grouped[int(r["physical_uavs"])].append(r)
    budgets=sorted(grouped)
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.7),layout="constrained")
    for ax,field,title in zip(axes,("survey_completion_pct","completed"),
                             ("Mean work completed","Completed missions")):
        means=[]
        for n in budgets:
            values=[float(r[field]) if field!="completed" else 100.*(r[field]=="True") for r in grouped[n]]
            means.append(np.mean(values))
            ax.text(n,min(102.,means[-1]+4),f"{means[-1]:.1f}%",ha="center",fontsize=8)
        ax.plot(budgets,means,lw=1.45,marker="o",c=PALETTE[0])
        ax.set(xlabel="Total physical UAVs",ylabel="Percent by survey deadline",
               title=title,xticks=budgets,ylim=(0,108))
        ax.grid(axis="y",alpha=.15)
    export(root,fig,"07_completion_vs_physical_fleet")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    root=parser.parse_args().out
    geo,events,measurements,horizon=load(root)
    geography(root,geo,events)
    energy(root,geo,events,horizon)
    activity(root,events,horizon)
    availability(root,events,horizon)
    workload(root,geo,events,horizon,measurements)
    replacements(root,measurements)
    fleet(root,measurements)
    print("Seven PDF and 600 DPI PNG figure pairs")


if __name__=="__main__":
    main()
