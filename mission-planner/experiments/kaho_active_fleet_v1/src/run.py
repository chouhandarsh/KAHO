"""Run the frozen Phase 1 comparison and save routes and unsuccessful trials."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from dataclasses import asdict, replace
import gzip
import hashlib
import io
import json
from math import dist, fsum
from pathlib import Path
import platform

import numpy as np

from environment import CATEGORIES, environment, grids, lanes, load_config
from equations import g2, g3, g4, g5
from fleet import combine, enumerate_cuts, forced_allocation, grid_plans, within_budget
from routes import Catalog, TOL, execute

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = "9ca9f21be31d451c617c2d0319a198229334eaf12fcf3ef208f07381e3282689"
WORK_KINDS = ("survey", "transition", "turn", "observation_transit", "observe")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analytical_grid(region, scans, c):
    distance = dist(region.center, c.base_m)
    travel_s = distance/c.travel_speed_mps
    journey_j = travel_s*c.travel_power_w
    # The centroid endpoint and zero default setup are inputs to G3 and G4.
    h = g3(c.initial_j, journey_j, journey_j, c.upload_j, c.safety_j, c.survey_power_w)
    cap = g4(1., h, c.deadline_s, travel_s+c.setup_s)
    counts = [len(lane.tasks) for lane in scans]
    areas = [lane.width*lane.length for lane in scans]
    weights = [g2(a, c.survey_speed_mps, c.strip_spacing_m, c.followup_s, n/a)
               for a, n in zip(areas, counts, strict=True)]
    estimate = fsum(weights)
    expected = g2(region.area, c.survey_speed_mps, c.strip_spacing_m, c.followup_s,
                  c.followup_probability*sum(len(lane.buildings) for lane in scans)/region.area)
    # A declared additive single-block diagnostic from preflight positions and geometry.
    cross = 0 if c.scan_axis == "y" else 1
    rounding = fsum(lane.length for lane in scans)/c.survey_speed_mps-region.area/(c.survey_speed_mps*c.strip_spacing_m)
    transition = dist(scans[0].start, scans[-1].start)/c.survey_speed_mps
    inter_strip_turns = 2*(len(scans)-1)*c.turn_90_s
    detour = fsum(2*abs(b.point[cross]-lane.start[cross])/c.survey_speed_mps+4*c.turn_90_s
                  for lane in scans for b in lane.tasks if b.point[cross] != lane.start[cross])
    row = dict(grid=region.id, x0=region.xmin, y0=region.ymin, x1=region.xmax, y1=region.ymax,
               area_m2=region.area, strips=len(scans), buildings=sum(len(lane.buildings) for lane in scans),
               followups=sum(counts), estimated_task_density_m2=sum(counts)/region.area,
               g2_wu=estimate, g2_expected_count_wu=expected, corrected_wu=estimate+rounding+transition+inter_strip_turns+detour,
               estimated_rounding_s=rounding, estimated_strip_transitions_s=transition,
               estimated_inter_strip_turn_s=inter_strip_turns, estimated_followup_access_s=detour,
               proxy_out_m=distance, proxy_out_j=journey_j, proxy_return_j=journey_j,
               readiness_s=travel_s+c.setup_s, g3_energy_s=h, g4_capacity_wu=cap,
               tight_capacity="energy" if h < max(0, c.deadline_s-travel_s-c.setup_s) else "deadline_or_tie")
    return row, weights


def fleet_trial(scenario, policy, available, routes, catalogs, config, totals, cache, output):
    area, tasks, planned_energy_bad, planned_deadline_bad, finished = 0., set(), 0, 0, 0
    executed_energy, last_work, last_return, violations = 0., 0., 0., 0
    for vehicle, (grid, route) in enumerate(routes, 1):
        route_id = f"{grid}:{route.lo}-{route.hi}:{int(route.ascending)}:{int(route.forward)}"
        if route_id not in cache:
            catalog = catalogs[grid]
            legs = catalog.legs(route)
            replay = execute(legs, config)
            cache[route_id] = replay
            output.trace(dict(
                scenario=scenario, route_id=route_id,
                planned=[asdict(leg) for leg in legs],
                executed=[dict(leg_kind=leg.kind, end=leg.end, time_s=t, remaining_j=j)
                          for leg, t, j in replay["trace"]]))
        replay = cache[route_id]
        assert replay["finished"] == route.feasible
        assert not tasks.intersection(replay["task_ids"])
        tasks.update(replay["task_ids"])
        area += replay["area_m2"]
        executed_energy += replay["energy_j"]
        planned_energy_bad += not route.battery_ok
        planned_deadline_bad += not route.deadline_ok
        violations += replay["reserve_violation"]
        finished += replay["finished"]
        last_work = max(last_work,replay["last_work_s"])
        last_return = max(last_return,replay["returned_s"])
        output.row("route_trials", dict(
            scenario=scenario, policy=policy, available=available, aircraft=vehicle, grid=grid, route_id=route_id,
            strip_start=route.lo, strip_stop_exclusive=route.hi, ascending=route.ascending, forward=route.forward,
            planned_ready_s=route.ready_s, planned_survey_s=route.survey_s, planned_return_s=route.return_s,
            planned_energy_j=route.joules, planned_battery_violation=not route.battery_ok,
            planned_deadline_violation=not route.deadline_ok, executed_abort=replay["stop"],
            executed_area_m2=replay["area_m2"], executed_tasks=len(replay["task_ids"]),
            executed_return_s=replay["returned_s"], executed_energy_j=replay["energy_j"],
            executed_battery_violation=replay["reserve_violation"]))
    denominator = totals["area"]/(config.survey_speed_mps*config.strip_spacing_m) + config.followup_s*len(totals["ids"])
    actual = area/(config.survey_speed_mps*config.strip_spacing_m) + config.followup_s*len(tasks)
    assert area <= totals["area"]+TOL and tasks <= totals["ids"]
    complete = abs(area-totals["area"]) <= TOL and tasks == totals["ids"]
    result = dict(
        scenario=scenario, policy=policy, available=available, assigned=len(routes), routes_finished=finished,
        feasible=complete and violations == 0, mission_completion_s=last_work if complete else None,
        last_work_s=last_work, all_recovered_s=last_return, completed_area_m2=area,
        completed_followups=len(tasks), completed_wu=actual,
        completed_workload_pct=min(100.,100.*actual/denominator) if denominator else 100.,
        battery_constraint_violations=planned_energy_bad, deadline_violations=planned_deadline_bad,
        executed_battery_violations=violations, mission_deadline_missed=not complete,
        energy_j=executed_energy, energy_wh=executed_energy/3600)
    assert last_work <= config.deadline_s+TOL
    output.row("fleet_trials", result)
    return result


def evaluate(category, seed, name, c, output):
    regions = grids(*c.region_m, c.grid_side_m)
    buildings = environment(c, regions, category, seed)
    totals = dict(area=fsum(g.area for g in regions), ids={b.id for b in buildings if b.followup})
    grid_rows, analytical_weights, catalogs, options = [], {}, {}, []
    checked_cuts, verified_grids, seen = 0, 0, set()
    for g in regions:
        scans = lanes(g, buildings, c)
        for lane in scans:
            for b in lane.buildings:
                assert b.id not in seen
                seen.add(b.id)
                output.row("buildings", dict(scenario=name, building=b.id, grid=g.id, strip=lane.id,
                                             x_m=b.point[0], y_m=b.point[1], followup=b.followup))
        row, weights = analytical_grid(g, scans, c)
        analytical_weights[g.id] = weights
        catalog = catalogs[g.id] = Catalog(scans, c)
        nominal = catalog.legs(min(catalog.options[0,len(scans)], key=lambda r: (r.finish_s, r.joules)))
        duration = {k: fsum(s.seconds for s in nominal if s.kind == k) for k in WORK_KINDS}
        observed = fsum(duration.values())
        expected_area = fsum(s.area_m2 for s in nominal)
        assert abs(expected_area-g.area) <= TOL
        assert {s.task_id for s in nominal if s.task_id is not None} == {b.id for lane in scans for b in lane.tasks}
        plans = grid_plans(g.id, catalog, weights)
        options.append(plans)
        full_counts = {k for k,p in plans.items() if abs(row["g2_wu"]-p.completed_wu) <= TOL}
        if len(scans) <= c.exhaustive_strip_limit:
            enumerated, checked = enumerate_cuts(catalog)
            assert full_counts == enumerated
            checked_cuts += checked
            verified_grids += 1
        grid_rows.append(dict(
            scenario=name, category=category, **row, observed_wu=observed,
            workload_underestimate_wu=observed-row["g2_wu"],
            corrected_underestimate_wu=observed-row["corrected_wu"],
            observed_outbound_m=fsum(s.distance_m for s in nominal if s.kind == "outbound"),
            observed_return_m=fsum(s.distance_m for s in nominal if s.kind == "return"),
            observed_strip_m=fsum(s.distance_m for s in nominal if s.kind == "survey"),
            observed_transition_m=fsum(s.distance_m for s in nominal if s.kind == "transition"),
            observed_survey_energy_j=observed*c.survey_power_w,
            route_minimum=min(full_counts, default=None), **{f"{k}_s": v for k,v in duration.items()}))
    assert seen == {b.id for b in buildings}
    caps = [r["g4_capacity_wu"] for r in grid_rows]
    allocations, prediction = g5([r["g2_wu"] for r in grid_rows], caps)
    corrected_allocation, corrected = g5([r["corrected_wu"] for r in grid_rows], caps)
    _, expected = g5([r["g2_expected_count_wu"] for r in grid_rows], caps)
    for row, n, adjusted in zip(grid_rows, allocations, corrected_allocation, strict=True):
        output.row("grids", dict(**row, g5_grid=n, g5_corrected_grid=adjusted))
    plans = combine(options)
    total_wu = fsum(r["g2_wu"] for r in grid_rows)
    boundary = min((k for k,p in plans.items() if abs(total_wu-p.completed_wu) <= TOL), default=None)
    minima = [r["route_minimum"] for r in grid_rows]
    assert boundary == (None if None in minima else sum(minima))
    tested_high = min(sum(len(x.lanes) for x in catalogs.values()),
                      max(prediction or 0, boundary or 0, corrected or 0, 2)+2)
    if boundary is None:
        tested_high = max(tested_high,sum(len(x.lanes) for x in catalogs.values()))
    # Include all budgets from zero, with required ±1/±2 even if they exceed the strip count.
    tested_high = max(tested_high, (prediction or 0)+2)
    cache = {}
    for budget in range(tested_high+1):
        trial = fleet_trial(name, "best_static_budget", budget, within_budget(plans,budget).routes,
                            catalogs, c, totals, cache, output)
        assert trial["feasible"] == (boundary is not None and budget >= boundary)
        if budget == boundary:
            minimum_trial = trial
    forced = {}
    for label, counts, n in (("g5_grid_assignment", allocations, prediction),
                             ("overhead_grid_assignment", corrected_allocation, corrected)):
        if n is None:
            continue
        routes = tuple(r for g, k, p in zip(regions, counts, options, strict=True)
                       for r in forced_allocation(g.id, catalogs[g.id], k, analytical_weights[g.id], p))
        forced[label] = fleet_trial(name, label, n, routes, catalogs, c, totals, cache, output)
    tested = forced.get("g5_grid_assignment", {})
    row = dict(
        scenario=name, category=category, seed=seed, grid_count=len(regions), buildings=len(buildings),
        followups=len(totals["ids"]), estimated_workload_wu=total_wu,
        observed_workload_wu=fsum(r["observed_wu"] for r in grid_rows),
        corrected_workload_wu=fsum(r["corrected_wu"] for r in grid_rows),
        predicted_active=prediction, expected_count_predicted_active=expected, corrected_active=corrected,
        route_min_active=boundary, last_tested_budget=tested_high, exhaustive_grids=verified_grids,
        exhaustive_cut_partitions=checked_cuts, g5_assignment_feasible=tested.get("feasible"),
        g5_assignment_mission_completion_s=tested.get("mission_completion_s"),
        g5_assignment_completed_workload_pct=tested.get("completed_workload_pct"),
        g5_assignment_battery_violations=tested.get("battery_constraint_violations"),
        g5_assignment_deadline_violations=tested.get("deadline_violations"),
        g5_assignment_energy_j=tested.get("energy_j"),
        corrected_assignment_feasible=forced.get("overhead_grid_assignment", {}).get("feasible"),
        minimum_mission_completion_s=minimum_trial["mission_completion_s"] if boundary is not None else None,
        minimum_energy_j=minimum_trial["energy_j"] if boundary is not None else None)
    row["workload_underestimate_wu"] = row["observed_workload_wu"]-total_wu
    row["workload_underestimate_pct_observed"] = (100*row["workload_underestimate_wu"]/row["observed_workload_wu"]
                                                if row["observed_workload_wu"] else 0.)
    output.row("scenarios", row)
    return row


class Evidence:
    def __init__(self, stack, path):
        self.open = stack.enter_context
        self.path = path
        self.writers = {}
        stream = self.open((path / "waypoints.jsonl.gz").open("wb"))
        compressed = self.open(gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0))
        self.trace_file = self.open(io.TextIOWrapper(compressed, encoding="utf-8", newline="\n"))

    def row(self, table, row):
        if table not in self.writers:
            f = self.open((self.path / f"{table}.csv").open("w", newline="", encoding="utf-8"))
            self.writers[table] = csv.DictWriter(f, list(row))
            self.writers[table].writeheader()
        self.writers[table].writerow(row)

    def trace(self, data):
        self.trace_file.write(json.dumps(data, ensure_ascii=True, separators=(",",":"))+"\n")


def aggregate(rows, destination):
    grouped = {}
    for r in rows:
        grouped.setdefault(r["category"] if not r["scenario"].startswith("stress_") else r["scenario"], []).append(r)
    summaries = []
    for key, group in grouped.items():
        comparable = [r for r in group if r["predicted_active"] is not None and r["route_min_active"] is not None]
        gaps = Counter(np.sign(r["predicted_active"]-r["route_min_active"]) for r in comparable)
        corrections = Counter(np.sign(r["corrected_active"]-r["route_min_active"]) for r in comparable)
        summaries.append(dict(
            category=key, scenarios=len(group), comparable=len(comparable),
            mean_g2_wu=float(np.mean([r["estimated_workload_wu"] for r in group])),
            mean_observed_wu=float(np.mean([r["observed_workload_wu"] for r in group])),
            mean_underestimate_pct=float(np.mean([r["workload_underestimate_pct_observed"] for r in group])),
            underpredict_active=gaps[-1], match_active=gaps[0], overpredict_active=gaps[1],
            corrected_under=corrections[-1], corrected_match=corrections[0], corrected_over=corrections[1],
            g5_grid_assignment_passes=sum(r["g5_assignment_feasible"] is True for r in group),
            corrected_assignment_passes=sum(r["corrected_assignment_feasible"] is True for r in group),
            no_feasible_route=sum(r["route_min_active"] is None for r in group)))
    with destination.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    raw = args.out / "raw"
    if raw.exists():
        raise FileExistsError(f"{raw} already exists. Use a new output directory to preserve the prior run.")
    raw.mkdir(parents=True)
    config = load_config(args.config)
    settings = dict(
        config=asdict(config), config_sha256=sha(args.config),
        code_sha256={p.name:sha(p) for p in sorted((ROOT/"src").glob("*.py"))},
        manuscript_main_tex_sha256=MANUSCRIPT, python=platform.python_version(), numpy=np.__version__,
        platform=platform.platform())
    (raw / "run_metadata.json").write_text(json.dumps(settings,indent=2)+"\n", encoding="utf-8")
    rows = []
    with ExitStack() as stack:
        output = Evidence(stack, raw)
        rows.append(evaluate("deterministic", 0, "deterministic", config, output))
        print("Deterministic case complete", flush=True)
        for category in CATEGORIES:
            for seed in range(config.random_seeds):
                rows.append(evaluate(category, seed, f"{category}_{seed:02d}", config, output))
            print(category, config.random_seeds, "seeds complete", flush=True)
        for name, values in (("short_deadline", {"deadline_s": 1080}), ("insufficient_energy", {"battery_endurance_s": 60}),
                             ("upload", {"upload_s": 20, "upload_power_w": 180})):
            rows.append(evaluate("deterministic", 0, "stress_"+name, replace(config,**values), output))
    aggregate(rows, args.out / "summary.csv")
    print("Wrote", len(rows), "scenarios including stress tests", flush=True)


if __name__ == "__main__":
    main()
