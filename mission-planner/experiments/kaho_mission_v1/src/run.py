"""Execute the locked controls first, then the bounded pilot matrix."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
from statistics import mean

import numpy as np

from config import configuration, load, override
from controls import cases, run_case
from geography import make_world
from metrics import measure
from mission import Mission

ROOT=Path(__file__).resolve().parents[1]
PDF_SHA="2e65850aa334d323ac0535caf6ac192cb4a7b20ac35b3c31e53dba8321ea8468"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        output=csv.DictWriter(f,list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def provenance(conf):
    parent=ROOT.parent/"kaho_active_fleet_v1"/"results"
    saved=json.loads((parent/"verification.json").read_text(encoding="utf-8"))
    old={}
    for file,expected in saved["sha256"].items():
        observed=digest(parent/file)
        if expected!=observed:
            raise ValueError(f"Prior Phase 1 evidence differs from its recorded hash: {file}")
        old[file]=observed
    return dict(manuscript="KAHO (17).pdf",manuscript_sha256=PDF_SHA,
                configuration_sha256=digest(conf),python=platform.python_version(),
                numpy=np.__version__,platform=platform.platform(),
                preserved_phase1_hashes=old,
                source_sha256={p.name:digest(p) for p in sorted((ROOT/"src").glob("*.py"))})


def result_row(setting,seed,conf,mission):
    return dict(setting=setting,seed=seed,deadline_s=conf.deadline_s,endurance_s=conf.endurance_s,
                battery_service_mode=conf.service.mode,
                nominal_battery_service_s=(conf.service.swap_s if conf.service.mode=="swap" else conf.service.charge_s),
                layout=conf.buildings.layout,density_per_km2=conf.buildings.density_per_km2,
                buildings=len(mission.world.buildings),**measure(mission))


def geometry(path,mission):
    w=mission.world
    write_json(path,dict(config=asdict(mission.config),grids=[asdict(g) for g in w.grids],
                        cells=[asdict(c) for c in w.cells],buildings=[asdict(b) for b in w.buildings]))


def summarize(records):
    groups={}
    for row in records:
        groups.setdefault(row["setting"],[]).append(row)
    output=[]
    means=("survey_completion_pct","responsibility_area_pct","independent_footprint_area_pct","sorties",
           "battery_retirements","replacement_events","reused_uavs","reserve_shortages","unfinished_wu",
           "energy_wh","travel_s","productive_survey_s","service_interruption_grid_s","servicing_queue_wait_s")
    for name,rows in groups.items():
        completed=[r["completion_s"] for r in rows if r["completed"]]
        failure=Counter(r["failure_reason"] for r in rows if not r["completed"])
        first=rows[0]
        output.append(dict(
            setting=name,replicates=len(rows),physical_uavs=first["physical_uavs"],
            initial_active_uavs=first["initial_active_uavs"],initial_reserve_uavs=first["initial_reserve_uavs"],
            deadline_s=first["deadline_s"],endurance_s=first["endurance_s"],
            nominal_battery_service_s=first["nominal_battery_service_s"],
            service_mode=first["battery_service_mode"],layout=first["layout"],density_per_km2=first["density_per_km2"],
            successful=len(completed),success_pct=100*len(completed)/len(rows),
            mean_success_completion_s=mean(completed) if completed else None,
            deadline_violations=sum(r["deadline_violations"] for r in rows),
            energy_safety_violations=sum(r["energy_safety_violations"] for r in rows),
            composed_failure_counts="; ".join(f"{key}={failure[key]}" for key in sorted(failure)),
            **{f"mean_{key}":mean(r[key] for r in rows) for key in means}))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/default.yaml")
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    parser.add_argument("--controls-only",action="store_true")
    args=parser.parse_args()
    raw,events=args.out/"raw",args.out/"events"
    if raw.exists() or events.exists():
        raise FileExistsError("Use a new output directory. A previous run is present.")
    raw.mkdir(parents=True)
    events.mkdir()
    data=load(args.config)
    meta=provenance(args.config)
    controls={}
    for name,c in cases(data).items():
        mission,result=run_case(name,c)
        result.update(case=name,passed=True,deadline_s=c.deadline_s,nominal_endurance_s=c.endurance_s)
        controls[name]=result
        mission.log.write(events/f"control_{name}.jsonl.gz")
        if name=="B":
            geometry(raw/"control_B_geometry.json",mission)
        print("Control",name,"passed",flush=True)
    write_csv(raw/"controls.csv",list(controls.values()))
    write_json(raw/"configuration_and_provenance.json",dict(evidence=meta,configuration=data))
    if args.controls_only:
        return
    rows=[]
    for setting,changes in data["pilots"]["settings"].items():
        c=configuration(override(data,changes))
        for seed in range(data["pilots"]["replicates"]):
            mission=Mission(c,make_world(c,seed)).run()
            rows.append(result_row(setting,seed,c,mission))
            mission.log.write(events/f"{setting}_{seed:02d}.jsonl.gz")
            if setting=="default" and seed==0:
                geometry(raw/"default_00_geometry.json",mission)
        print(setting,data["pilots"]["replicates"],"replicates",flush=True)
    write_csv(raw/"missions.csv",rows)
    write_csv(args.out/"summary.csv",summarize(rows))
    print("Saved",len(rows),"pilot missions",flush=True)


if __name__=="__main__":
    main()
