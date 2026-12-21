"""Reproduce Phase 0, freeze policies, then run the independent paired missions."""
import argparse
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from versioned import ENGINE,PAPER_HASH,PAYLOADS,PHASE0,ROOT,TIMING,sha
from config import configuration,load,override
from geography import make_world
from metrics import measure
from mission import Mission

from analytical import analytical_rows
from integration import execute
from policies import DYNAMIC,POLICIES
from preservation import Link
from retirement_metrics import score


def read(path):
    with path.open(newline="",encoding="utf8") as f:
        return list(csv.DictReader(f))


def jsonfile(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


class Tables:
    def __init__(self,path,stack):
        self.path,self.stack = path,stack
        self.writers={}

    def add(self,table,row):
        if table not in self.writers:
            file=self.stack.enter_context((self.path/f"{table}.csv").open("w",newline="",encoding="utf8"))
            w=csv.DictWriter(file,fieldnames=list(row))
            w.writeheader()
            self.writers[table]=w
        self.writers[table].writerow(row)


def reproduce(output,phase0,data):
    target=output/"development"
    if target.exists():
        raise FileExistsError(f"Development data exists at {target}")
    target.mkdir(parents=True)
    golden=PHASE0/"results"
    reference={int(r["seed"]):r for r in read(golden/"raw/missions.csv") if r["setting"]=="default"}
    assert set(reference)==set(range(30))
    config=configuration(phase0)
    count=0
    with TemporaryDirectory(prefix="kaho_retirement_phase0_") as temp, ExitStack() as stack:
        tables=Tables(target,stack)
        work=Path(temp)/"events.jsonl.gz"
        for seed,row in sorted(reference.items()):
            run=Mission(config,make_world(config,seed)).run()
            run.log.write(work)
            digest=sha(work)
            assert digest==sha(golden/"events"/f"default_{seed:02d}.jsonl.gz"),seed
            for key,value in measure(run).items():
                assert (str(value) if value is not None else "")==row[key],(seed,key,value,row[key])
            tables.add("phase0_reproduction",dict(seed=seed,events_sha256=digest,metrics_exact=True,events_exact=True))
            count+=1
        for seed in data["development_seeds"]:
            world=make_world(config,seed)
            for policy in POLICIES.values():
                mission=execute(config,world,policy,Link(**data["link"]),seed)
                stats,_,_=score(mission)
                tables.add("policy_smoke",dict(seed=seed,policy=policy.name,**stats))
        for row in analytical_rows():
            tables.add("analytical_reference",row)
    print("All",count,"original default missions reproduced byte for byte",flush=True)
    test=subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-v"],
                        cwd=ROOT,capture_output=True,text=True,check=True)
    (target/"tests.log").write_text(test.stdout+test.stderr,encoding="utf8")


def lock_data(path):
    simulator=("versioned.py","preservation.py","policies.py","integration.py",
               "retirement_metrics.py","analytical.py","retirement_run.py")
    return dict(protocol_sha256=sha(path),code_sha256={n:sha(ROOT/"src"/n) for n in simulator},
                phase0_engine_sha256=ENGINE,phase0_config_sha256=sha(PHASE0/"configs/default.yaml"),
                manuscript_sha256=PAPER_HASH,payload_evidence=TIMING,payloads=PAYLOADS)


def freeze(output,path,data):
    directory=output/"development"
    checks=read(directory/"phase0_reproduction.csv")
    assert len(checks)==30 and all(r["events_exact"]==r["metrics_exact"]=="True" for r in checks)
    seeds=list(range(data["final_seed_start"],data["final_seed_start"]+data["final_seed_count"]))
    assert not set(seeds)&set(range(30)) and not set(seeds)&set(data["development_seeds"])
    lock=output/"protocol_lock.json"
    if lock.exists():
        raise FileExistsError(lock)
    jsonfile(lock,dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),final_seeds=seeds,
                       phase0_reproduction_sha256=sha(directory/"phase0_reproduction.csv"),**lock_data(path)))
    print("Frozen independent evaluation seeds and policies",flush=True)


def final(output,path,phase0,data):
    locked=json.loads((output/"protocol_lock.json").read_text(encoding="utf8"))
    assert all(locked[k]==v for k,v in lock_data(path).items()),"Frozen code or protocol changed"
    assert sha(output/"development/phase0_reproduction.csv")==locked["phase0_reproduction_sha256"]
    raw,logs=output/"raw",output/"events"
    if raw.exists() or logs.exists():
        raise FileExistsError("Preserve this run. Use a fresh output directory.")
    raw.mkdir()
    logs.mkdir()
    jsonfile(raw/"metadata.json",dict(python=platform.python_version(),platform=platform.platform(),
                                     numpy=np.__version__,protocol=data,lock=locked))
    total=0
    base_reuse={}
    with ExitStack() as stack:
        table=Tables(raw,stack)
        for name,scenario in data["scenarios"].items():
            environment=scenario.get("phase0_setting","default")
            delta=phase0["pilots"]["settings"][environment]
            config=configuration(override(phase0,delta))
            link=Link(**{**data["link"],**scenario.get("link",{})})
            names=POLICIES if scenario["group"]=="all" else DYNAMIC
            for seed in locked["final_seeds"]:
                world=make_world(config,seed)
                for policy_name in names:
                    policy=POLICIES[policy_name]
                    filename=f"{name}_{policy_name}_{seed}.jsonl.gz"
                    k=environment,seed
                    shared=policy_name=="Dynamic-NoKT"
                    if shared and k in base_reuse:
                        metrics,landings,intervals,filename,digest=base_reuse[k]
                    else:
                        mission=execute(config,world,policy,link,seed)
                        metrics,landings,intervals=score(mission)
                        p=logs/filename
                        mission.log.write(p)
                        digest=sha(p)
                        if shared:
                            base_reuse[k]=metrics,landings,intervals,filename,digest
                    row=dict(scenario=name,policy=policy_name,seed=seed)
                    table.add("missions",dict(
                        **row,bandwidth_mbps=link.bandwidth_mbps,deadline_s=config.deadline_s,
                        endurance_s=config.endurance_s,payload=policy.payload or "none",
                        event_file=filename,event_sha256=digest,**metrics))
                    for item in landings:
                        table.add("landings",dict(**row,**item))
                    for item in intervals:
                        table.add("interruptions",dict(**row,**item))
                    total+=1
            print(name,"complete",flush=True)
    print(total,"paired policy runs recorded",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("develop","freeze","final"))
    p.add_argument("--protocol",type=Path,default=ROOT/"configs/protocol.yaml")
    p.add_argument("--out",type=Path,default=ROOT/"results")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data=load(args.protocol)
    phase0=load(PHASE0/"configs/default.yaml")
    if args.stage=="develop":
        reproduce(args.out,phase0,data)
    elif args.stage=="freeze":
        freeze(args.out,args.protocol,data)
    else:
        final(args.out,args.protocol,phase0,data)


if __name__=="__main__":
    main()
