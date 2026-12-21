"""Score completed missions without treating sorties or intervals as replicates."""
from collections import Counter
from math import fsum, isclose
from statistics import mean

from versioned import ENGINE
from metrics import measure as phase0_measure


def gaps(events):
    """Deadline-capped intervals; no duplicate credit for an open interruption."""
    opened={"route":{},"observation":{}}
    out=[]
    def close(kind,grid,end,censored,successor=None):
        start,predecessor=opened[kind].pop(grid)
        out.append(dict(kind=kind,grid=grid,started_s=start,ended_s=end,duration_s=end-start,
                        censored=censored,predecessor=predecessor,successor=successor))
    for r in events:
        event=r["event"]
        t,g=r["time_s"],r["grid"]
        if event=="battery_retirement":
            for pending in opened.values():
                pending.setdefault(g,(t,r["uav"]))
        elif event=="survey_ready" and g in opened["route"]:
            close("route",g,t,False,r["uav"])
        elif event=="task_done" and g in opened["observation"]:
            close("observation",g,t,False,r["uav"])
        elif event=="mission_deadline":
            for kind,pending in opened.items():
                for grid in sorted(pending):
                    close(kind,grid,t,True)
    assert not any(opened.values())
    return out


def score(mission):
    base=phase0_measure(mission)
    events=mission.log.rows
    counters=Counter(r["event"] for r in events)
    retired={(r["uav"],r["sortie"]) for r in events if r["event"]=="battery_retirement"}
    landings=[dict(uav=r["uav"],sortie=r["sortie"],grid=r["grid"],landed_s=r["time_s"],
                   landing_j=r["battery_j"],excess_j=r["battery_j"]-mission.config.safe_j,
                   after_retirement=(r["uav"],r["sortie"]) in retired) for r in events if r["event"]=="land"]
    intervals=gaps(events)
    preservation_ops=[r for r in events if r["event"]=="op_end" and r["kind"] in {"serialize","upload_setup","upload"}]
    ser_j=fsum(r["used_j"] for r in preservation_ops if r["kind"]=="serialize")
    tx_j=fsum(r["used_j"] for r in preservation_ops if r["kind"]!="serialize")
    ser_s=fsum(r["duration_s"] for r in preservation_ops if r["kind"]=="serialize")
    tx_s=fsum(r["duration_s"] for r in preservation_ops if r["kind"]!="serialize")
    assert counters["upload_attempt"]==counters["upload_failed"]+counters["upload_succeeded"]
    assert isclose(fsum(r["duration_s"] for r in intervals if r["kind"]=="observation"),
                   base["service_interruption_grid_s"],abs_tol=1e-8,rel_tol=1e-11)
    completed_wu=base["total_workload_wu"]-base["unfinished_wu"]
    retirement=[r for r in landings if r["after_retirement"]]
    attempts=[r for r in events if r["event"]=="preservation_skipped"]
    misses=Counter(r["reason"] for r in attempts)
    row=dict(
        **base,completed_wu=completed_wu,energy_per_wu=base["energy_j"]/completed_wu if completed_wu else None,
        serialization_j=ser_j,radio_upload_j=tx_j,preservation_j=ser_j+tx_j,
        serialization_s=ser_s,radio_upload_s=tx_s,preservation_s=ser_s+tx_s,
        upload_attempts=counters["upload_attempt"],uploads_succeeded=counters["upload_succeeded"],
        uploads_failed=counters["upload_failed"],cached_skips=counters["preservation_cached"],
        skipped_preservation=len(attempts),
        skipped_reasons="|".join(f"{k}:{v}" for k,v in sorted(misses.items())),
        safety_interventions=sum(r["safety_intervention"] for r in events if r["event"]=="retirement_decision"),
        mandatory_guard_stops=sum(r["mandatory_guard"] for r in events if r["event"]=="retirement_decision"),
        mean_landing_j=mean(r["landing_j"] for r in landings) if landings else None,
        mean_excess_landing_j=mean(r["excess_j"] for r in landings) if landings else None,
        mean_retirement_excess_j=mean(r["excess_j"] for r in retirement) if retirement else None,
        min_landing_j=min((r["landing_j"] for r in landings),default=None),
        route_delay_grid_s=fsum(r["duration_s"] for r in intervals if r["kind"]=="route"),
        route_censored=sum(r["censored"] for r in intervals if r["kind"]=="route"),
        observation_interruption_grid_s=base["service_interruption_grid_s"],
        observation_censored=base["censored_interruptions"],
        completion_probability_pct=100*int(base["completed"]),
        deadline_capped_completion_s=base["completion_s"] if base["completed"] else mission.config.deadline_s)
    return row,landings,intervals
