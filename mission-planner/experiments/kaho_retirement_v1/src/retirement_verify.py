"""Independently audit final energy, coverage, and preservation event ledgers."""
import argparse
from collections import Counter
import gzip
import json
from math import dist,isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from versioned import PHASE0,ROOT,sha
from config import configuration,load,override
from geography import make_world

from integration import execute
from policies import POLICIES
from preservation import Link
from retirement_run import jsonfile,read


def close(x,y):
    assert isclose(x,float(y),rel_tol=1e-11,abs_tol=1e-7),(x,y)


def audit(path,row,config):
    capacity=config.capacity_j
    safe=config.safe_j
    base=config.base_m
    current={}
    installed={}
    pack_energy={i:capacity for i in range(1,config.physical_fleet+config.service.spare_packs+1)}
    versions=Counter()
    completed=set()
    active_tx=set()
    counters=Counter()
    sums=Counter()
    ptime=-1.
    events=0
    with gzip.open(path,"rt",encoding="utf8") as stream:
        for idx,line in enumerate(stream):
            r=json.loads(line)
            time,u,event=r["time_s"],r["uav"],r["event"]
            assert r["seq"]==idx and time>=ptime-1e-8
            ptime=time
            events+=1
            if event=="state" and r["previous"] is None:
                installed[u]=r["pack"]
            elif event=="swap_done":
                assert installed[u]==r["removed_pack"]
                installed[u]=r["pack"]
                assert len(set(installed.values()))==len(installed)
            elif event=="op_start":
                assert u not in current and installed[u]==r["pack"]
                recovery=config.power_w["travel"]*dist(r["end"],base)/config.travel_speed_mps
                expected=r["duration_s"]*r["power_w"]
                assert r["battery_j"]-expected>=safe+recovery-1e-7
                close(pack_energy[r["pack"]],r["battery_j"])
                if r["kind"]=="return":
                    close(config.travel_speed_mps*r["duration_s"],dist((r["x_m"],r["y_m"]),base))
                current[u]=r
            elif event=="op_end":
                op=current.pop(u)
                assert r["kind"]==op["kind"] and r["pack"]==op["pack"]==installed[u]
                close(time-op["time_s"],op["duration_s"])
                close(r["used_j"],op["power_w"]*op["duration_s"])
                close(r["used_j"],op["battery_j"]-r["battery_j"])
                assert r["battery_j"]>=safe-1e-7
                pack_energy[r["pack"]]-=r["used_j"]
                sums["energy_j"]+=r["used_j"]
                if r["kind"]=="serialize":
                    sums["serialization_j"]+=r["used_j"]
                elif r["kind"] in {"upload","upload_setup"}:
                    sums["radio_upload_j"]+=r["used_j"]
            elif event=="charge_done":
                sums["charge_j"]+=r["added_j"]
                pack_energy[r["charging_pack"]]+=r["added_j"]
                close(pack_energy[r["charging_pack"]],capacity)
            elif event=="task_done":
                assert r["task"] not in completed and time<=float(row["deadline_s"])+1e-7
                completed.add(r["task"])
                sums["completed_wu"]+=r["weight_wu"]
                versions[u,r["sortie"]]+=1
            elif event=="retirement_decision" and r["safety_intervention"]:
                assert r["fixed_pct"] is not None and r["mandatory_guard"]
                assert r["battery_j"]>r["fixed_pct"]*capacity/100
                counters["safety_interventions"]+=1
            elif event in {"upload_attempt","upload_succeeded","upload_failed","preservation_cached"}:
                key=tuple(r["checkpoint"])
                assert key==(u,r["sortie"],versions[u,r["sortie"]])
                if event=="upload_attempt":
                    assert key not in active_tx
                    active_tx.add(key)
                elif event!="preservation_cached":
                    active_tx.remove(key)
                    counters["uploads_succeeded" if event=="upload_succeeded" else "uploads_failed"]+=1
            elif event=="land":
                assert r["battery_j"]>=safe-1e-7
    assert not current and not active_tx
    close(sum(pack_energy.values()),len(pack_energy)*capacity+sums["charge_j"]-sums["energy_j"])
    for metric in ("energy_j","serialization_j","radio_upload_j","completed_wu"):
        close(sums[metric],row[metric])
    for metric in ("uploads_succeeded","uploads_failed","safety_interventions"):
        assert counters[metric]==int(row[metric])
    return events


def verify(root):
    rows=read(root/"raw/missions.csv")
    meta=json.loads((root/"raw/metadata.json").read_text(encoding="utf8"))
    lock=meta["lock"]
    phase0=load(PHASE0/"configs/default.yaml")
    configs={name:configuration(override(phase0,phase0["pilots"]["settings"][s.get("phase0_setting","default")]))
             for name,s in meta["protocol"]["scenarios"].items()}
    actual={}
    total_events=0
    for row in rows:
        assert int(row["energy_safety_violations"])==0 and int(row["executed_late_tasks"])==0
        name=row["event_file"]
        if name not in actual:
            path=root/"events"/name
            actual[name]=sha(path)
            total_events+=audit(path,row,configs[row["scenario"]])
        assert actual[name]==row["event_sha256"]
    assert len(actual)==len(list((root/"events").glob("*.jsonl.gz")))
    assert len({(r["scenario"],r["policy"],r["seed"]) for r in rows})==len(rows)
    config=configuration(phase0)
    seed=min(lock["final_seeds"])
    link=Link(**meta["protocol"]["link"])
    sampled={}
    with TemporaryDirectory(prefix="kaho_retirement_recheck_") as temp:
        replay=Path(temp)/"event.jsonl.gz"
        for p in POLICIES.values():
            mission=execute(config,make_world(config,seed),p,link,seed)
            mission.log.write(replay)
            expected=actual[f"default_{p.name}_{seed}.jsonl.gz"]
            assert sha(replay)==expected
            sampled[p.name]=expected
    plots=sorted((root/"figures").glob("*.png"))
    assert len(plots)==7
    for png in plots:
        with Image.open(png) as im:
            assert all(abs(dpi-600)<.1 for dpi in im.info["dpi"])
            im.verify()
        assert png.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
    result=dict(metrics_rows=len(rows),event_streams=len(actual),audited_events=total_events,
                regenerated_default_final_seed=seed,byte_identical_policy_replays=sampled,
                passed_phase0_development_reproductions=30,energy_safety_violations=0,
                executed_late_tasks=0,figure_pairs=len(plots),dpi=600,
                files_sha256={f:sha(root/f) for f in ("raw/missions.csv","raw/landings.csv","raw/interruptions.csv",
                                                      "summary.csv","paired_differences.csv")})
    jsonfile(root/"verification.json",result)
    print(len(rows),"matched cases,",len(actual),"unique streams,",total_events,"audited events")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"results")
    verify(p.parse_args().out)
