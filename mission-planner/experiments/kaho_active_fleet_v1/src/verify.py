"""Audit the saved ledgers and optionally compare an independent rerun."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from math import dist, isclose
from pathlib import Path
import subprocess
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NUMERIC_FILES = ("summary.csv", "raw/scenarios.csv", "raw/grids.csv", "raw/buildings.csv",
                 "raw/fleet_trials.csv", "raw/route_trials.csv", "raw/waypoints.jsonl.gz")


def read(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check_traces(path, baseline, configs):
    out = {}
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            config = configs.get(row["scenario"],baseline)
            base = tuple(config["base_m"])
            initial = config["battery_endurance_s"]*config["survey_power_w"]
            safe = initial*config["safety_fraction"]
            key = row["scenario"],row["route_id"]
            assert key not in out
            point, time, energy, area, tasks = base,0.,0.,0.,set()
            planned = row["planned"]
            assert tuple(planned[0]["start"]) == tuple(planned[-1]["end"]) == base
            assert all(a["end"]==b["start"] for a,b in zip(planned[:-1],planned[1:]))
            for index,event in enumerate(row["executed"]):
                end = tuple(event["end"])
                if event["leg_kind"]=="early_return":
                    assert end==base and index==len(row["executed"])-1
                    seconds = dist(point,end)/config["travel_speed_mps"]
                    power = config["travel_power_w"]
                else:
                    leg = planned[index]
                    assert leg["kind"]==event["leg_kind"]
                    assert tuple(leg["start"])==point and tuple(leg["end"])==end
                    seconds,power = leg["seconds"],leg["watts"]
                    area += leg["area_m2"]
                    task=leg["task_id"]
                    if task is not None:
                        assert task not in tasks
                        tasks.add(task)
                    if leg["kind"] not in {"upload","return"}:
                        assert event["time_s"] <= config["deadline_s"]+1e-7
                time += seconds
                energy += seconds*power
                assert isclose(time,event["time_s"],abs_tol=1e-7,rel_tol=0.)
                assert isclose(initial-energy,event["remaining_j"],abs_tol=1e-7,rel_tol=0.)
                assert event["remaining_j"] >= safe-1e-7
                point = end
            assert point==base
            out[key] = (area,len(tasks),time,energy)
    return out


def verify(root, repeat):
    metadata = json.loads((root/"raw/run_metadata.json").read_text(encoding="utf-8"))
    rows = read(root/"raw/scenarios.csv")
    primary = [r for r in rows if not r["scenario"].startswith("stress_")]
    stress = [r for r in rows if r["scenario"].startswith("stress_")]
    baseline = metadata["config"]
    configs = {"stress_short_deadline": dict(baseline,deadline_s=1080),
               "stress_insufficient_energy": dict(baseline,battery_endurance_s=60),
               "stress_upload": dict(baseline,upload_s=20,upload_power_w=180)}
    # Use each stress case's independent operating parameters while reconciling the shared log.
    return verify_records(root, repeat, primary, stress, baseline, configs)


def verify_records(root, repeat, primary, stress, baseline, configs):
    all_rows = primary+stress
    original = root/"raw/waypoints.jsonl.gz"
    # Read the trace once. Config is resolved from the row before any energy check.
    traces = check_traces(original, baseline, configs)
    grid_trials = read(root/"raw/fleet_trials.csv")
    route_trials = read(root/"raw/route_trials.csv")
    by_scenario = defaultdict(dict)
    for row in grid_trials:
        if row["policy"]=="best_static_budget":
            by_scenario[row["scenario"]][int(row["available"])] = row
        assert int(row["executed_battery_violations"]) == 0
    for scenario in all_rows:
        tested = by_scenario[scenario["scenario"]]
        boundary = next((k for k in sorted(tested) if tested[k]["feasible"]=="True"),None)
        assert boundary == (int(scenario["route_min_active"]) if scenario["route_min_active"] else None)
        if scenario["predicted_active"]:
            n = int(scenario["predicted_active"])
            assert all(k in tested for k in range(max(0,n-2),n+3))
    assignments = defaultdict(set)
    for row in route_trials:
        key = row["scenario"],row["policy"],row["available"],row["grid"]
        block = set(range(int(row["strip_start"]),int(row["strip_stop_exclusive"])))
        assert not assignments[key].intersection(block)
        assignments[key].update(block)
        recorded = traces[row["scenario"],row["route_id"]]
        columns = ("executed_area_m2","executed_tasks","executed_return_s","executed_energy_j")
        assert all(isclose(a,float(row[k]),abs_tol=1e-7,rel_tol=0.) for a,k in zip(recorded,columns))
    counts = Counter(r["category"] for r in primary)
    assert counts.pop("deterministic") == 1
    if baseline["random_seeds"]:
        assert len(counts)==5 and set(counts.values())=={baseline["random_seeds"]}
    for png in sorted((root/"figures").glob("*.png")):
        with Image.open(png) as im:
            assert all(abs(dpi-600)<.1 for dpi in im.info["dpi"])
            im.verify()
        assert png.with_suffix(".pdf").read_bytes()[:5]==b"%PDF-"
    assert len(list((root/"figures").glob("*.png")))==5
    files = {p:digest(root/p) for p in NUMERIC_FILES}
    if repeat:
        assert files == {p:digest(repeat/p) for p in NUMERIC_FILES}
    test = subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-v"],
                          cwd=ROOT,capture_output=True,text=True,check=True)
    (root/"tests.log").write_text(test.stdout+test.stderr,encoding="utf-8")
    evidence = dict(
        primary_scenarios=len(primary), stress_scenarios=len(stress), randomized_by_category=dict(counts),
        grid_cut_partitions=sum(int(r["exhaustive_cut_partitions"]) for r in all_rows),
        fleet_trials=len(grid_trials), route_assignments=len(route_trials),
        complete_waypoint_ledgers_checked=len(traces), figures=5, png_dpi=600,
        identical_rerun_artifact_count=len(files) if repeat else None,
        sha256=files, tests="Passed. See tests.log.")
    if repeat:
        rerun = json.loads((repeat/"raw/run_metadata.json").read_text(encoding="utf-8"))
        evidence["rerun_simulator_source_sha256"] = {k:v for k,v in rerun["code_sha256"].items()
                                                    if k in {"environment.py","equations.py","fleet.py","routes.py","run.py"}}
    (root/"verification.json").write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf-8")
    print({k:v for k,v in evidence.items() if k!="sha256"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    parser.add_argument("--repeat",type=Path)
    args = parser.parse_args()
    verify(args.out,args.repeat)
