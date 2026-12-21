"""IEEE single-column figures from verified numerical tables and one sortie ledger."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from retirement_run import read
from versioned import ROOT

BLUE="#0072B2"
GREEN="#00876A"
RED="#B45135"
GRAY="#5A616B"
NAMES=("Fixed-20-KAHO","Fixed-25-KAHO","Fixed-30-KAHO","Dynamic-NoKT","Dynamic-FullModel",
       "Dynamic-KAHO","Fixed-20-NoKT","Fixed-25-NoKT","Fixed-30-NoKT")
SHORT=("20 K","25 K","30 K","Dyn N","Dyn F","Dyn K","20 N","25 N","30 N")
COLORS=(BLUE,BLUE,BLUE,GRAY,RED,GREEN,GRAY,GRAY,GRAY)
matplotlib.rcParams.update({"font.family":"DejaVu Serif","font.size":7.5,"pdf.fonttype":42,
                            "axes.spines.right":False,"axes.spines.top":False,
                            "axes.axisbelow":True,"legend.fontsize":6.7})


def export(output,fig,name):
    fig.savefig(output/f"{name}.pdf",bbox_inches="tight",pad_inches=.03)
    fig.savefig(output/f"{name}.png",dpi=600,bbox_inches="tight",pad_inches=.03)
    plt.close(fig)


def finish(ax,label):
    ax.set_ylabel(label)
    ax.grid(axis="y",alpha=.20,linewidth=.5)


def analytical(out,rows):
    fig,ax=plt.subplots(figsize=(3.44,2.42),layout="constrained")
    names={"none":"No transfer","light":"KAHO","full":"Full model"}
    for model,color,style in (("none",GRAY,"-"),("light",BLUE,"--"),("full",RED,"-")):
        lines=[r for r in rows if r["model"]==model and float(r["rate_mbps"])==10]
        ax.plot([float(r["distance_m"]) for r in lines],[float(r["threshold_pct"]) for r in lines],
                linestyle=style,label=names[model],lw=1.0,color=color)
    ax.set_xlabel("Distance to base (m)")
    finish(ax,"Retirement threshold (%)")
    ax.legend(loc="upper left",frameon=False)
    export(out,fig,"01_threshold_vs_distance")
    fig,ax=plt.subplots(figsize=(3.44,2.42),layout="constrained")
    for model,color in (("light",BLUE),("full",RED)):
        lines=[r for r in rows if r["model"]==model and r["distance_m"]=="0"]
        ax.plot([float(r["rate_mbps"]) for r in lines],[float(r["eq19_upload_j"]) for r in lines],
                marker="o",markersize=2.7,lw=1.0,color=color,label=names[model])
    ax.set(xscale="log",yscale="log",xlabel="Effective bandwidth (Mbps)")
    finish(ax,"Transmission energy (J)")
    ax.legend(frameon=False)
    export(out,fig,"02_upload_energy_vs_bandwidth")


def point_plot(ax,summary,metric,factor):
    for i,(p,color) in enumerate(zip(NAMES,COLORS)):
        r=summary[p,metric]
        val=float(r["mean"])*factor
        lo,hi=float(r["lower95"])*factor,float(r["upper95"])*factor
        ax.vlines(i,lo,hi,color=color,lw=1.05)
        ax.scatter(i,val,marker="o" if not p.startswith("Fixed") else "s",color=color,s=9,zorder=3)


def policy_ticks(ax):
    ax.set_xticks(range(len(SHORT)),SHORT,rotation=45,ha="right")
    ax.axvline(2.5,color=".8",linewidth=.55)
    ax.axvline(5.5,color=".8",linewidth=.55)


def policy_charts(out,summary):
    for metric,label,scale,fname in (
        ("productive_survey_s","Productive survey (aircraft-min)",1/60,"03_productive_survey"),
        ("survey_completion_pct","Reference work completed (%)",1,"04_mission_workload"),
    ):
        fig,ax=plt.subplots(figsize=(3.44,2.38),layout="constrained")
        point_plot(ax,summary,metric,scale)
        policy_ticks(ax)
        finish(ax,label)
        export(out,fig,fname)
    fig,axes=plt.subplots(2,1,figsize=(3.44,3.37),layout="constrained",sharex=True)
    point_plot(axes[0],summary,"mean_retirement_excess_j",.001)
    finish(axes[0],"Landing excess (kJ)")
    point_plot(axes[1],summary,"safety_interventions",1)
    finish(axes[1],"Fixed-threshold overrides")
    policy_ticks(axes[1])
    export(out,fig,"05_landing_energy_and_interventions")
    fig,ax=plt.subplots(figsize=(3.44,2.40),layout="constrained")
    point_plot(ax,summary,"observation_interruption_grid_s",1/60)
    policy_ticks(ax)
    finish(ax,"Observation gap (grid-min)")
    export(out,fig,"06_observation_interruption")


def trajectory(root,out):
    seed=min(json.loads((root/"protocol_lock.json").read_text())["final_seeds"])
    with gzip.open(root/"events"/f"default_Dynamic-KAHO_{seed}.jsonl.gz","rt",encoding="utf8") as f:
        events=[json.loads(line) for line in f]
    upload=next(r for r in events if r["event"]=="upload_succeeded")
    rows=[r for r in events if (r["uav"],r["sortie"])==(upload["uav"],upload["sortie"])]
    retire=next(r for r in rows if r["event"]=="battery_retirement")
    landing=next(r for r in rows if r["event"]=="land")
    start=next(r for r in rows if r["event"]=="op_start")
    wire=next(r for r in rows if r["event"]=="upload_attempt")
    ret=next(r for r in rows if r["event"]=="op_start" and r["kind"]=="return")
    points=[(r["time_s"],r["battery_j"]) for r in rows if r["event"] in {"op_start","op_end"}]
    fig,axes=plt.subplots(2,1,figsize=(3.44,3.55),layout="constrained")
    axes[0].plot([(t-start["time_s"])/60 for t,_ in points],[e/1000 for _,e in points],c=BLUE,lw=1)
    axes[0].axhline(54.,color=GRAY,ls=":",lw=.8)
    for event,label,color in ((retire,"Retire",RED),(landing,"Land",GRAY)):
        t=(event["time_s"]-start["time_s"])/60
        axes[0].axvline(t,ls="--",color=color,lw=.65)
        axes[0].text(t,220 if label=="Retire" else 185,label,rotation=90,ha="right",va="top",color=color)
    finish(axes[0],"Battery energy (kJ)")
    axes[0].set_xlabel("Sortie time (min)")
    tr=retire["time_s"]
    dt=ret["time_s"]-tr
    select=[(t-tr,e-retire["battery_j"]) for t,e in points if tr-1e-7<=t<=ret["time_s"]+1e-7]
    axes[1].plot(*zip(*select),c=BLUE,lw=1)
    axes[1].axvspan(wire["time_s"]-tr,dt,alpha=.15,color=GREEN,label="Upload")
    axes[1].axvline(0,color=RED,ls="--",lw=.7)
    axes[1].axvline(dt,color=GRAY,ls="--",lw=.7)
    axes[1].annotate("Return starts",(dt,select[-1][1]),xytext=(-4,9),textcoords="offset points",ha="right")
    axes[1].annotate("Retire",(0,0),xytext=(3,-10),textcoords="offset points",ha="left")
    finish(axes[1],"Change from retirement (J)")
    axes[1].set_xlabel("Seconds since retirement")
    axes[1].legend(loc="upper right",frameon=False)
    axes[1].xaxis.set_major_locator(MaxNLocator(5))
    export(out,fig,"07_representative_battery_trajectory")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"results")
    root=p.parse_args().out
    directory=root/"figures"
    directory.mkdir(exist_ok=True)
    summary={(r["policy"],r["metric"]):r for r in read(root/"summary.csv") if r["scenario"]=="default"}
    analytical(directory,read(root/"development/analytical_reference.csv"))
    policy_charts(directory,summary)
    trajectory(root,directory)
    print("Wrote seven PDF and 600 DPI PNG figure pairs",flush=True)


if __name__=="__main__":
    main()
