"""Reconcile all logs and audit a fresh seed-zero replay in every pilot setting."""
import argparse
from collections import Counter
import csv
import gzip
import json
from math import isclose
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image

from config import configuration, override
from controls import cases
from geography import make_world
from mission import Mission
from run import ROOT, digest, write_json
from uav import ALLOWED, State


def close(a,b):
    assert isclose(a,b,rel_tol=1e-11,abs_tol=1e-7),(a,b)


def audit_events(path,c):
    active={}
    states={}
    installed={i:i for i in range(1,c.physical_fleet+1)}
    packs={i:c.capacity_j for i in range(1,c.physical_fleet+c.service.spare_packs+1)}
    unused=set(packs)-set(installed.values())
    bays={}
    charging={}
    tasks=set()
    counts=Counter()
    flights=Counter()
    totals=Counter()
    first=0.
    prior=-1.
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        for number,line in enumerate(stream):
            e=json.loads(line)
            t,event,u=e["time_s"],e["event"],e["uav"]
            assert e["seq"]==number and t>=prior-1e-8
            prior=t
            counts[event]+=1
            if event=="state":
                state=State(e["state"])
                assert u not in active
                assert state==State.AVAILABLE if u not in states else state in ALLOWED[states[u]]
                states[u]=state
            elif event=="op_start":
                assert u not in active and installed[u]==e["pack"]
                close(packs[installed[u]],e["battery_j"])
                active[u]=e
            elif event=="op_end":
                start=active.pop(u)
                assert start["kind"]==e["kind"] and installed[u]==e["pack"]==start["pack"]
                assert start["end"]==[e["x_m"],e["y_m"]]
                close(t-start["time_s"],start["duration_s"])
                used=start["duration_s"]*start["power_w"]
                close(used,e["used_j"])
                totals["energy_j"]+=used
                packs[installed[u]]-=used
                close(packs[installed[u]],e["battery_j"])
                assert e["battery_j"]>=c.safe_j-1e-7
            elif event=="swap_start":
                pack=e["replacement_pack"]
                assert pack in unused and len(bays)<c.service.swap_bays
                unused.remove(pack)
                bays[u]=pack,t
            elif event=="swap_done":
                pack,started=bays.pop(u)
                close(t-started,c.service.swap_s)
                assert e["removed_pack"]==installed[u] and pack==e["pack"]
                installed[u]=pack
                assert len(set(installed.values()))==len(installed)
            elif event=="charge_start":
                pack=e["charging_pack"]
                assert pack not in charging and len(charging)<c.service.chargers
                assert installed.get(u)==pack if u is not None else pack not in installed.values()
                charging[pack]=t
            elif event=="charge_done":
                pack=e["charging_pack"]
                close(t-charging.pop(pack),c.service.charge_s)
                close(packs[pack]+e["added_j"],c.capacity_j)
                packs[pack]=c.capacity_j
                if u is None:
                    unused.add(pack)
            elif event=="task_done":
                assert e["task"] not in tasks and t<=c.deadline_s+1e-7
                tasks.add(e["task"])
                totals["work_wu"]+=e["weight_wu"]
                counts["coverage_done"]+=e["task_kind"]=="coverage"
            elif event=="service_gap":
                close(t-e["started_s"],e["duration_s"])
                totals["interruption_s"]+=e["duration_s"]
            elif event=="mission_work_complete":
                first=t
            if event in {"initial_grid_dispatch","replacement_dispatch"}:
                flights[u]+=1
    assert not active and not bays and not charging
    return counts,totals,flights,first


def read(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    output=parser.parse_args().out
    meta=json.loads((output/"raw/configuration_and_provenance.json").read_text(encoding="utf-8"))
    pilot=meta["configuration"]
    configs={name:configuration(override(pilot,opts)) for name,opts in pilot["pilots"]["settings"].items()}
    rows=read(output/"raw/missions.csv")
    controls=read(output/"raw/controls.csv")
    assert Counter(r["setting"] for r in rows)=={name:pilot["pilots"]["replicates"] for name in configs}
    verified_events=0
    for kind, r in [("pilot",r) for r in rows]+[("control",r) for r in controls]:
        if kind=="pilot":
            name=f"{r['setting']}_{int(r['seed']):02d}"
            c=configs[r["setting"]]
        else:
            name=f"control_{r['case']}"
            c=cases(pilot)[r["case"]]
        counts,totals,flights,time=audit_events(output/"events"/f"{name}.jsonl.gz",c)
        assert counts["mission_deadline"]==1
        assert counts["battery_retirement"]==int(r["battery_retirements"])
        assert counts["replacement_dispatch"]==int(r["replacement_events"])
        assert counts["reserve_shortage"]==int(r["reserve_shortages"])
        assert counts["coverage_done"]==int(r["covered_cells"])
        assert sum(flights.values())==int(r["sorties"])
        assert sum(n>1 for n in flights.values())==int(r["reused_uavs"])
        if r["completion_s"]:
            close(time,float(r["completion_s"]))
        close(totals["energy_j"],float(r["energy_j"]))
        close(totals["work_wu"]+float(r["unfinished_wu"]),float(r["total_workload_wu"]))
        close(totals["interruption_s"],float(r["service_interruption_grid_s"]))
        verified_events+=sum(v for k,v in counts.items() if k!="coverage_done")
    rerun={}
    with TemporaryDirectory(prefix="kaho_mission_replay_") as temp:
        artifact=Path(temp)/"replay.jsonl.gz"
        for name,c in configs.items():
            Mission(c,make_world(c,0)).run().log.write(artifact)
            original=output/"events"/f"{name}_00.jsonl.gz"
            assert digest(artifact)==digest(original)
            rerun[name]=digest(original)
    pngs=sorted((output/"figures").glob("*.png"))
    assert len(pngs)==7
    for png in pngs:
        with Image.open(png) as image:
            assert all(abs(resolution-600)<.1 for resolution in image.info["dpi"])
            image.verify()
        assert png.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
    test=subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-v"],
                        cwd=ROOT,capture_output=True,text=True,check=True)
    (output/"tests.log").write_text(test.stdout+test.stderr,encoding="utf-8")
    evidence=dict(control_logs=len(controls),pilot_logs=len(rows),events_reconciled=verified_events,
                  byte_identical_seed_zero_replays=rerun,vector_pdf_and_600_dpi_pairs=len(pngs),
                  summary_sha256=digest(output/"summary.csv"),tests="Passed. See tests.log.")
    write_json(output/"verification.json",evidence)
    print(f"Audited {len(controls)+len(rows)} event streams and {verified_events:,} events.")
    print(f"Verified {len(rerun)} byte-identical pilot replays and {len(pngs)} figure pairs.")


if __name__=="__main__":
    main()
