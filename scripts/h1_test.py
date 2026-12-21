"""Shared checks and paths for the frozen H1 study."""
import csv,json,hashlib
from pathlib import Path

out=Path("results/h1_test")
out.mkdir(exist_ok=True)
conf=json.loads(Path("configs/13_test.yaml").read_text(encoding="utf-8-sig"))
targets=conf["targets"]
seeds=conf["seeds"]
domains=sorted(targets+["midwest-flooding","santa-rosa-wildfire"])
def sha(b):
    return hashlib.sha256(b).hexdigest()
def read(path):
    with open(path,encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
def save(path,rows):
    with (out/path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def guard():
    b=Path("results/h1_validation/protocol_lock.json").read_bytes()
    if sha(b)!=conf["lock_sha256"]:
        raise ValueError("Lock changed")
    for path,digest in json.loads(b).items():
        if sha(Path(path).read_bytes())!=digest:
            raise ValueError(path)
    rows=read("results/h1/locked_parents.csv")
    if sorted({r["domain"] for r in rows if r["target"]=="test"})!=targets or len({r["parent_id"] for r in rows})!=455:
        raise ValueError("Target boundary")
    return rows
def name(t,d="source",seed=0):
    return f"{t}__{d}_{seed}"
def arms():
    return [("source",0)]+[(d,s) for d in domains for s in seeds]
def tiles(t):
    return [r for r in read(out/"tiles.csv") if r["target"]==t]

