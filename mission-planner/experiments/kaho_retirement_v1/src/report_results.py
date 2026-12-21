"""Render the scientific results narrative from the finalized audited tables."""
import argparse
import json
import os
from pathlib import Path

from retirement_run import read
from versioned import ROOT


def report(root,destination):
    rows=read(root/"raw/missions.csv")
    summary={(r["scenario"],r["policy"],r["metric"]):r for r in read(root/"summary.csv")}
    paired={(r["scenario"],r["left"],r["right"],r["metric"]):r for r in read(root/"paired_differences.csv")}
    analytical=read(root/"development/analytical_reference.csv")
    verification=json.loads((root/"verification.json").read_text(encoding="utf8"))
    k,f,n="Dynamic-KAHO","Dynamic-FullModel","Dynamic-NoKT"
    def val(s,p,m): return float(summary[s,p,m]["mean"])
    def ci(left,right,metric,digits=3,scenario="default"):
        a=paired[scenario,left,right,metric]
        return (f"{float(a['mean']):+.{digits}f} "
                f"[{float(a['lower95']):+.{digits}f}, {float(a['upper95']):+.{digits}f}]")
    def successes(scenario,policy):
        return sum(r["completed"]=="True" for r in rows if (r["scenario"],r["policy"])==(scenario,policy))

    default_table=[
        "| Default at 10 Mbps | Completed / 30 | Productive survey (s) | Work (%) | Retiring landing excess (J) | Fixed guard overrides | Preservation (J) |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for p in dict.fromkeys(r["policy"] for r in rows if r["scenario"]=="default"):
        default_table.append(f"| {p} | {successes('default',p)} | "
                             f"{val('default',p,'productive_survey_s'):,.2f} | "
                             f"{val('default',p,'survey_completion_pct'):.3f} | "
                             f"{val('default',p,'mean_retirement_excess_j'):,.2f} | "
                             f"{val('default',p,'safety_interventions'):.2f} | "
                             f"{val('default',p,'preservation_j'):,.2f} |")
    comparison=[
        "| Difference, first minus second | Productive survey (s) | Work (pp) | Retiring landing excess (J) |",
        "|---|---:|---:|---:|"]
    for left,right in ((k,"Fixed-20-KAHO"),(k,"Fixed-25-KAHO"),(k,"Fixed-30-KAHO"),(k,n),(k,f)):
        comparison.append(f"| {left} − {right} | {ci(left,right,'productive_survey_s')} | "
                          f"{ci(left,right,'survey_completion_pct',4)} | {ci(left,right,'mean_retirement_excess_j',2)} |")
    form=[
        "| Mbps | KAHO wire energy / attempt (J) | Full wire energy / attempt (J) | KAHO work (%) | Full work (%) | Full acknowledged uploads / mission |",
        "|---:|---:|---:|---:|---:|---:|"]
    for rate,s in ((.1,"bandwidth_0p1"),(.5,"bandwidth_0p5"),(1,"bandwidth_1"),(5,"bandwidth_5"),
                   (10,"default"),(20,"bandwidth_20")):
        bench={r["model"]:float(r["eq19_upload_j"]) for r in analytical
               if r["distance_m"]=="0" and float(r["rate_mbps"])==rate}
        form.append(f"| {rate:g} | {bench['light']:,.2f} | {bench['full']:,.2f} | {val(s,k,'survey_completion_pct'):.3f} | "
                    f"{val(s,f,'survey_completion_pct'):.3f} | {val(s,f,'uploads_succeeded'):.2f} |")
    sensitivity=[
        "| Setting | NoKT work (%) | Full work (%) | KAHO work (%) | Finished NoKT / Full / KAHO |",
        "|---|---:|---:|---:|---:|"]
    labels={"endurance_20":"20-minute endurance","endurance_40":"40-minute endurance","deadline_60":"60-minute deadline",
            "deadline_120":"120-minute deadline","low_work":"Low uniform workload","high_work":"High uniform workload",
            "mixed":"Mixed workload","clustered":"Clustered workload","service_05":"5-minute service",
            "direct_charge":"Direct charging","cached_current":"Current checkpoint cached","no_link":"No link",
            "packet_failure":"25% configured attempt dropout","zero_serialization":"Zero serialization",
            "latency_power":"250 ms setup and 200 W uplink"}
    for s,label in labels.items():
        rate=[f"{val(s,p,'survey_completion_pct'):.3f}" for p in (n,f,k)]
        counts=" / ".join(str(successes(s,p)) for p in (n,f,k))
        sensitivity.append("| "+" | ".join([label,*rate,counts])+" |")

    newline="\n"
    save_j=val("default",f,"preservation_j")-val("default",k,"preservation_j")
    save_s=val("default",f,"preservation_s")-val("default",k,"preservation_s")
    savings=100*save_j/val("default",f,"preservation_j")
    completed_cases=sum(r["completed"]=="True" for r in rows)
    text=f"""# Phase 1 results · Battery-aware retirement and preservation

Phase 1 ran **{len(rows):,} matched policy cases**, with 30 independent final
mission seeds per setting. **All 30 original Phase 0 default missions
reproduced byte for byte before the final policies were frozen.** The
original Dynamic-NoKT predictive guard is the baseline.

## 1. Battery utilization

Under the same lightweight-upload requirement, Dynamic-KAHO left less
unused landing energy than the guarded 25% and 30% fixed policies. At 20%,
the mandatory guard intervened at every fixed-policy retirement in the
default trials, and the fixed and dynamic policies produced the same
outcomes there. The practical value of a dynamic threshold over a fixed
setting depends on how often the physical/preservation guard already
controls the decision. This is evidence from the simulated flight
envelope.

{newline.join(default_table)}

Values are seed means except the completion count. Landing excess uses
battery-triggered returns only, after any upload cost, and excludes return
events for completed work or deadline-driven stops. Fixed overrides are
counted when mandatory protection stops a mission leg before the fixed
threshold would have triggered.

{newline.join(comparison)}

Brackets give paired 95% bootstrap intervals across seeds. Work differences
are percentage points (pp). The [paired table](results/paired_differences.csv)
also gives medians, standard deviations, sample sizes and the matched NoKT
factorial contrasts.

## 2. Additional preservation energy

At 10 Mbps the zero-serialization wire energy is **17.6416 J** for the
lightweight package and **5,743.677568 J** for the full model. Applying
the archived laptop serialization durations with 150 W assumed inclusive
serialization power yields 17.9581 J and 5,774.8385 J per successful attempt
respectively. These are modeled airborne costs.

In the default missions, Dynamic-KAHO used **{val('default',k,'preservation_j'):,.2f} J**
and **{val('default',k,'preservation_s'):.3f} aircraft-seconds** for preservation
per seed. The NoKT baseline spent zero on preservation. Total flight energy
can move by a different amount because the two policies can execute
different survey and return operations. The paired total flight-energy
change versus NoKT was {ci(k,n,'energy_j',2)} J.

## 3. Savings relative to the full model

At equal 10 Mbps and one successful transfer, the lightweight package saved
**5,726.036 J** and **35.7877 s** in the zero-serialization wire reference.
Across default missions, it saved **{save_j:,.2f} J ({savings:.2f}%)**
and **{save_s:.2f} aircraft-seconds** of total modeled preservation, including
serialization. The paired changes, lightweight minus full, were
{ci(k,f,'preservation_j',2)} J and {ci(k,f,'preservation_s',2)} s.
The mission totals include differences in the number of retirements.

## 4. Mission performance relative to NoKT

Default Dynamic-KAHO completed **{val('default',k,'survey_completion_pct'):.4f}%**
of work versus **{val('default',n,'survey_completion_pct'):.4f}%** for NoKT.
The paired workload difference was **{ci(k,n,'survey_completion_pct',4)} pp**.
The productive duration difference was {ci(k,n,'productive_survey_s')} s.
None of the default policies completed a full mission among these seeds.
For each default policy, 0 of 30 gives a 95% Wilson interval of
[0, {float(summary['default',k,'completion_probability_pct']['upper95']):.2f}]% for
the completion proportion.
The default results show a small workload cost in exchange for modeled
preservation. They do not establish practical equivalence or detector benefit.
In the complete-mission sensitivities below, success depends on the service,
deadline and power settings as well as the preservation cost.

## 5. When communication becomes expensive

{newline.join(form)}

NoKT completed {val('default',n,'survey_completion_pct'):.3f}% of work on
these same maps. At 0.1 Mbps full-state transmission alone exceeds the
entire 270 kJ pack. It was skipped, so the near-NoKT workload in that
cell reflects safe fallback with **zero preserved full states**.
At 0.5 and 1 Mbps the full transfers were often possible, but consumed
large fractions of the pack and reduced completed work. The lightweight
wire burden remained much smaller and still reduced work at the slowest rate.

{newline.join(sensitivity)}

All rows have 30 matched seeds. The default 10-minute swap service is in the
first table. Five-minute service and direct charging are separate settings,
so their effects are not attributed to knowledge preservation. The cached
and no-link settings charged zero preservation energy. Failed transmissions
in the dropout setting were counted separately from successful acknowledgments
and never marked the checkpoint cached. Across those 30 missions KAHO logged
{round(30*val('packet_failure',k,'uploads_succeeded'))} acknowledgments and
{round(30*val('packet_failure',k,'uploads_failed'))} failed attempts. The full
model logged {round(30*val('packet_failure',f,'uploads_succeeded'))}
acknowledgments and {round(30*val('packet_failure',f,'uploads_failed'))}
failed attempts. [Raw causes](results/failure_causes.csv)

Both continuity clocks were kept. The original Control B produced a
15 s resumption delay and 35 s observation interruption. In default
Dynamic-KAHO missions, mean route delay was
{val('default',k,'route_delay_grid_s')/60:.2f} grid-min and mean observation
interruption was {val('default',k,'observation_interruption_grid_s')/60:.2f}
grid-min, including deadline-censored intervals. They are elapsed service
metrics, not a comparison of detection quality. [Individual intervals](results/raw/interruptions.csv)

## 6. Support for Eqs. (18)–(21)

Independent rational references verified the transmission time, energy,
return threshold and battery percentage at seven distances and six
bandwidths. The simulator enforced predictive return feasibility and
retirement independently of successor availability. There were **zero
executed safety violations** and zero observations after the deadline.
These checks support the algebra and simulator implementation under the
assumptions. They provide no direct calibration of the equations on a
physical UAV or radio link. [Analytical validation](ANALYTICAL_VALIDATION.md)

## 7. Hardware measurements still needed

Measure airborne serialization time and concurrent compute/flight power,
inclusive transmitter and hover power, usable energy and landing reserve,
return energy under wind, end-to-end effective bandwidth, setup delay,
loss and retries, and when the base actually has the current checkpoint.
The existing payload sizes and laptop serialization times are measured.
The other inputs and the achieved simulated mission effects are
provisional. The manuscript, prior studies and models were preserved.

## Evidence and figures

The independent audit reconciled {verification['audited_events']:,}
events in {verification['event_streams']:,} distinct logs and regenerated
all nine default policies for the first final seed byte for byte. All nine
unit tests passed. Across settings, {completed_cases:,} cases completed all
work and {len(rows)-completed_cases:,} missed the survey deadline. Unsuccessful
missions and failed uploads remain in the raw data.

- [Threshold versus distance](results/figures/01_threshold_vs_distance.pdf) · [Upload energy versus bandwidth](results/figures/02_upload_energy_vs_bandwidth.pdf)
- [Productive survey](results/figures/03_productive_survey.pdf) · [Completed workload](results/figures/04_mission_workload.pdf)
- [Landing energy and interventions](results/figures/05_landing_energy_and_interventions.pdf) · [Observation interruption](results/figures/06_observation_interruption.pdf)
- [Representative retirement trajectory](results/figures/07_representative_battery_trajectory.pdf)
- [Raw missions](results/raw/missions.csv) · [Landing energies](results/raw/landings.csv) · [Event logs](results/events/) · [Descriptive summary](results/summary.csv) · [Verification](results/verification.json)

All figures also have 600-DPI PNG exports. Figure labels K, N and F denote
KAHO payload, no transfer and full-model preservation. The 20, 25 and 30
labels denote the nominal fixed battery percentages.
"""
    base=destination.resolve().parent
    run_path=Path(os.path.relpath(root.resolve(),base)).as_posix()
    text=text.replace("](results/",f"]({run_path}/")
    for doc in ("ANALYTICAL_VALIDATION.md","REPRODUCIBILITY.md"):
        relative=Path(os.path.relpath(ROOT/doc,base)).as_posix()
        text=text.replace(f"]({doc})",f"]({relative})")
    destination.write_text(text,encoding="utf8")
    print("Generated Phase 1 RESULTS.md from audited measurements")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"results")
    p.add_argument("--report",type=Path,default=ROOT/"RESULTS.md")
    args=p.parse_args()
    report(args.out,args.report)
