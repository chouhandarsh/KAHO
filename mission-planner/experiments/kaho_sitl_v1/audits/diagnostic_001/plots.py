"""Render scientific diagnostic plots from measured audit tables."""
import os

from audit_common import OUT, read_csv, read_json, verify_preserved

os.environ.setdefault("MPLCONFIGDIR",str(OUT/"matplotlib_cache"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
NAMES={"hurricane-harvey":"Harvey","hurricane-harvey-north":"Harvey N",
       "hurricane-harvey-south":"Harvey S","hurricane-matthew":"Matthew",
       "hurricane-michael":"Michael","mexico-earthquake":"Mexico",
       "midwest-flooding":"Midwest","palu-tsunami":"Palu","santa-rosa-wildfire":"Santa Rosa"}
POLICY={
    "no_transfer":"No transfer","random_donor":"Random donor","highest_compatibility":"Highest K",
    "lowest_compatibility":"Lowest K","most_recent":"Most recent","positive_delta_k":"Positive ΔK",
    "random_match_gate":"Random, same accepted cases","random_match_rate":"Random, same event rate",
    "offline_oracle":"Offline oracle",
}


def save(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/f"{name}.png",dpi=180)
    plt.close(fig)


def heat(ax,array,xlabels,ylabels,is_gain,title,annotate=True,limit=None):
    if is_gain:
        lim=limit if limit is not None else max(.001,float(np.nanmax(np.abs(array))))
        norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
        mesh=ax.imshow(array,cmap="RdBu",norm=norm,aspect="auto")
    else:
        mesh=ax.imshow(array,cmap="YlGnBu",vmin=0,vmax=max(.001,float(np.nanmax(array))),aspect="auto")
    if annotate:
        for (i,j),v in np.ndenumerate(array):
            if np.isfinite(v):
                label=f"{v:+.3f}" if is_gain else (f"{v:.3f}" if v>=.001 else f"{v:.0e}")
                color="white" if (is_gain and abs(v)>.65*lim) or (not is_gain and v>.72*np.nanmax(array)) else "#102535"
                ax.text(j,i,label,ha="center",va="center",fontsize=8,color=color)
    ax.set(xticks=range(len(xlabels)),xticklabels=xlabels,yticks=range(len(ylabels)),
           yticklabels=ylabels,title=title)
    ax.tick_params(axis="x",labelrotation=40)
    return mesh


def plot_matrices():
    rows=read_csv(OUT/"complete_donor_target_matrix.csv")
    targets=sorted({r["target"] for r in rows if r["fresh_gain_pp"]!=""})
    donors=sorted({r["donor"] for r in rows})
    index={(r["target"],r["donor"]):r for r in rows}
    fields=("mean_K","fresh_gain_pp","adapted_gain_pp")
    arrays=[np.array([[float(index[t,d][f]) for d in donors] for t in targets]) for f in fields]
    extent=max(abs(a).max() for a in arrays[1:])
    fig,axes=plt.subplots(1,3,figsize=(16.5,5.0))
    for i,(ax,array,title) in enumerate(zip(axes,arrays,("Environmental K","Fresh receiver ΔAP","Adapted receiver ΔAP"))):
        mesh=heat(ax,array,list(map(NAMES.get,donors)),list(map(NAMES.get,targets)),i>0,title,limit=extent)
        for r,target in enumerate(targets):
            ax.add_patch(plt.Rectangle((donors.index(target)-.5,r-.5),1,1,fill=False,edgecolor="#2C2B29",linewidth=.8))
        fig.colorbar(mesh,ax=ax,shrink=.83)
    axes[0].set_ylabel("Target grid")
    fig.supxlabel("Donor grid. Outlined cells are own checkpoint references. ΔAP is in percentage points.")
    save(fig,"donor_target_matrices")


def plot_influence():
    rows=read_csv(OUT/"event_and_leave_one_out.csv")
    results=read_json(OUT/"h1_reproduction.json")
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.0),sharey=True)
    y=np.arange(len(rows))
    for ax in axes:
        ax.axvline(0,color="#55616D",lw=.8)
        ax.axvline(results["estimate"],color="#8FADB8",lw=1,linestyle="--")
        ax.set_yticks(y,labels=[NAMES[r["site"]] for r in rows])
        ax.set_xlabel("Spearman ρ")
        ax.set_xlim(-.7,.22)
    axes[0].scatter([float(r["event_rho"]) for r in rows],y,color="#1D5874")
    axes[0].set_title("Within each event")
    for i,r in enumerate(rows):
        axes[1].plot([float(r["loo_lower"]),float(r["loo_upper"])],[i,i],color="#BC8268")
        axes[1].scatter(float(r["leave_one_event_out"]),i,color="#994521")
    axes[1].set_title("After excluding the named event")
    axes[0].invert_yaxis()
    save(fig,"event_influence")


def plot_policy():
    index={r["policy"]:r for r in read_csv(OUT/"policy_summary.csv") if r["receiver"]=="combined"}
    fig,axes=plt.subplots(1,2,figsize=(11,5.3),sharey=True)
    for i,p in enumerate(POLICY):
        row=index[p]
        base=float(row["gain_pp_estimate"])
        axes[0].plot([float(row["gain_pp_lower"]),float(row["gain_pp_upper"])],[i,i],color="#1D5874")
        axes[0].scatter(base,i,color="#1D5874")
        axes[1].scatter(100*float(row["harm_per_decision_estimate"]),i,marker="o",color="#A3482B",
                        label="Per decision" if i==0 else None)
        if row["harm_among_accepted_estimate"]!="":
            axes[1].scatter(100*float(row["harm_among_accepted_estimate"]),i,marker="^",color="#245D78",
                            label="Among accepted" if i==1 else None)
    axes[0].axvline(0,color="#66717C",lw=.8)
    axes[0].set(yticks=range(len(POLICY)),yticklabels=list(POLICY.values()),xlabel="Mean ΔAP (percentage points)",
                title="Detection gain and 95% event interval")
    axes[1].set(xlabel="Harmful transfers (%)",title="Separate denominators")
    axes[1].legend(loc="lower right",fontsize=8)
    axes[0].invert_yaxis()
    save(fig,"policy_performance")


def plot_adaptation():
    rows=read_csv(OUT/"indicator_associations.csv")
    rows=[r for r in rows if r["estimate"]!=""]
    names={"clipped_fraction":"Clipped fraction","median_preclip_grad_norm":"Median pre-clip norm",
           "mean_image_loss":"Mean image loss","last_image_loss":"Last image loss",
           "mean_object_loss":"Mean object loss","effective_object_loss_share":"Weighted object loss share",
           "foreground_mean":"Foreground regions per batch","foreground_present_fraction":"Batches with foreground",
           "adapter_l2":"Adapter displacement","K_Bk":"Environmental K"}
    fig,ax=plt.subplots(figsize=(8.0,5.3))
    for i,r in enumerate(rows):
        color="#A3482B" if r["indicator"]=="K_Bk" else "#265C70"
        ax.plot([float(r["lower"]),float(r["upper"])],[i,i],color=color)
        ax.scatter(float(r["estimate"]),i,color=color)
    ax.axvline(0,color="#66717C",lw=.8)
    ax.set(yticks=range(len(rows)),yticklabels=[names[r["indicator"]] for r in rows],
           xlabel="Spearman ρ across candidate donors",title="Exploratory indicators and unadjusted 95% event intervals")
    ax.invert_yaxis()
    save(fig,"adaptation_indicators")

    if (OUT/"duration_summary.csv").is_file():
        rows=read_csv(OUT/"duration_summary.csv")
        fig,axes=plt.subplots(1,2,figsize=(10.4,4.0))
        colors={"fresh":"#256379","adapted":"#A34A2E"}
        for state,color in colors.items():
            subset=sorted((r for r in rows if r["receiver"]==state),key=lambda r:int(r["step"]))
            for ax,measure,mult in zip(axes,("gain_pp","harm"),(1,100)):
                steps=[int(r["step"]) for r in subset]
                center=np.array([float(r[f"{measure}_estimate"])*mult for r in subset])
                lo=np.array([float(r[f"{measure}_lower"])*mult for r in subset])
                hi=np.array([float(r[f"{measure}_upper"])*mult for r in subset])
                ax.errorbar(steps,center,yerr=[center-lo,hi-center],marker="o",color=color,label=state,capthick=1,capsize=3)
                ax.set(xticks=[2,4,8],xlabel="Updates in the donor checkpoint")
        axes[0].axhline(0,color="#66717C",lw=.8)
        axes[0].set_ylabel("Mean ΔAP (percentage points)")
        axes[1].set_ylabel("Candidate transfers that harm (%)")
        axes[0].legend()
        save(fig,"duration_comparison")


def plot_donors():
    rows=[r for r in read_csv(OUT/"donor_by_event.csv") if r["receiver"]=="fresh"]
    names=sorted({r["donor"] for r in rows})
    sites=sorted({r["site"] for r in rows})
    values={(r["donor"],r["site"]):float(r["centered_gain_pp"]) for r in rows}
    a=np.array([[values.get((d,s),np.nan) for s in sites] for d in names])
    fig,ax=plt.subplots(figsize=(8.9,5.0))
    mesh=heat(ax,a,list(map(NAMES.get,sites)),list(map(NAMES.get,names)),True,"Donor gain relative to other candidates (pp)")
    fig.colorbar(mesh,ax=ax)
    ax.set_xlabel("Target event")
    ax.set_ylabel("Donor")
    save(fig,"donor_consistency")


def plot_iou():
    rows=read_csv(OUT/"iou_rank_profile.csv")
    x=np.asarray([float(r["iou"]) for r in rows])
    y=np.asarray([float(r["estimate"]) for r in rows])
    low=np.asarray([float(r["lower"]) for r in rows])
    high=np.asarray([float(r["upper"]) for r in rows])
    fig,ax=plt.subplots(figsize=(8.6,4.0))
    ax.axhline(0,color="#55616D",lw=.8)
    ax.fill_between(x,low,high,color="#1D5874",alpha=.17,label="95% event interval")
    ax.plot(x,y,marker="o",color="#1D5874",label="Equal-event mean")
    ax.set(xticks=x,xticklabels=[f"{v:.2f}" for v in x],xlabel="IoU in the original COCO grid",
           ylabel="Spearman ρ",title="Compatibility and gain across fixed IoU endpoints")
    ax.legend()
    save(fig,"iou_profile")


if __name__=="__main__":
    verify_preserved()
    plot_matrices()
    plot_influence()
    plot_policy()
    plot_adaptation()
    plot_donors()
    plot_iou()
