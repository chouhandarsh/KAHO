"""Mission and coverage scorecard from independent event and geometry ledgers."""
from collections import Counter
from math import fsum, isclose

from battery import EPS
from cells import footprint, union_area


def measure(mission):
    c, world = mission.config,mission.world
    e=mission.log.rows
    counts=Counter(r["event"] for r in e)
    work=fsum(t.weight_wu for t in world.tasks.values())
    done=fsum(world.tasks[k].weight_wu for k in mission.completed)
    captured=[cell for cell in world.cells if cell.id in mission.completed]
    region_area=c.area_m[0]*c.area_m[1]
    responsibility=fsum(cell.area_m2 for cell in captured)
    geometric=union_area([footprint(cell.center,c) for cell in captured])
    assert 0<=responsibility<=geometric+1e-7<=region_area+2e-7
    if len(captured)==len(world.cells):
        assert isclose(geometric,region_area,abs_tol=1e-7,rel_tol=0.)
    energy=fsum(u.used_j for u in mission.vehicles.values())
    safety=sum(r["event"]=="op_end" and r["battery_j"]<c.safe_j-EPS for r in e)
    late=sum(r["event"]=="task_done" and r["time_s"]>c.deadline_s+EPS for r in e)
    resource_waits=Counter()
    queued={}
    for record in e:
        if record["event"]=="service_queue":
            queued[record["uav"]]=record["time_s"]
        elif record["event"] in {"swap_start","charge_start"} and record["uav"] is not None:
            elapsed=record["time_s"]-queued.pop(record["uav"])
            resource_waits["total_s"]+=elapsed
            resource_waits["waited"]+=elapsed>EPS
    gaps=[r for r in e if r["event"]=="service_gap"]
    failure=""
    if mission.completion_s is None:
        failure="|".join(sorted({p.block_reason or (
            "no_initial_positions" if not c.initial_active else "no_ready_uav_before_deadline")
            for p in mission.positions.values() if p.remaining_tasks}))
    result=dict(
        initial_active_uavs=c.initial_active,initial_reserve_uavs=c.physical_fleet-c.initial_active,
        initial_launches_at_t0=sum(r["event"]=="initial_grid_dispatch" and r["time_s"]==0 for r in e),
        physical_uavs=c.physical_fleet,sorties=sum(u.sortie for u in mission.vehicles.values()),
        battery_retirements=counts["battery_retirement"],replacement_requests=counts["replacement_request"],
        replacement_events=counts["replacement_dispatch"],reused_uavs=sum(u.sortie>1 for u in mission.vehicles.values()),
        reserve_shortages=counts["reserve_shortage"],
        completed=mission.completion_s is not None,completion_s=mission.completion_s,
        all_recovered_s=max((r["time_s"] for r in e if r["event"]=="land"),default=0.),
        survey_completion_pct=100*done/work if work else 100.,
        unfinished_wu=max(0.,work-done),total_workload_wu=work,
        covered_cells=len(captured),total_cells=len(world.cells),unfinished_cells=len(world.cells)-len(captured),
        unfinished_followups=sum(t.kind=="followup" and t.id not in mission.completed for t in world.tasks.values()),
        responsibility_area_pct=100*responsibility/region_area,
        independent_footprint_area_pct=100*geometric/region_area,
        energy_j=energy,energy_wh=energy/3600,
        travel_s=fsum(u.travel_s for u in mission.vehicles.values()),
        productive_survey_s=fsum(u.survey_s for u in mission.vehicles.values()),
        service_interruption_grid_s=fsum(r["duration_s"] for r in gaps),
        censored_interruptions=sum(r["censored"] for r in gaps),
        servicing_queue_wait_s=resource_waits["total_s"],servicing_queue_waits=resource_waits["waited"],
        servicing_queued_without_start=len(queued),deadline_violations=int(mission.completion_s is None),
        executed_late_tasks=late,energy_safety_violations=safety,failure_reason=failure)
    assert isclose(energy,fsum(r["used_j"] for r in e if r["event"]=="op_end"),rel_tol=1e-11)
    return result
