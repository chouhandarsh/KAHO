"""Integrity-checked, read-only interface to the Phase 0 simulator."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
PHASE0 = ROOT.parent / "kaho_mission_v1"
PARENT = ROOT.parents[2]
PAPER_HASH = "2e65850aa334d323ac0535caf6ac192cb4a7b20ac35b3c31e53dba8321ea8468"
PHASE0_MODULES = (
    "base_station.py","battery.py","cells.py","config.py","controls.py","event_log.py",
    "geography.py","grids.py","metrics.py","mission.py","routes.py","servicing.py","uav.py")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def check():
    evidence = json.loads((PHASE0/"results/raw/configuration_and_provenance.json").read_text(encoding="utf8"))["evidence"]
    expected = evidence["source_sha256"]
    actual = {name:sha(PHASE0/"src"/name) for name in PHASE0_MODULES}
    assert all(expected[name]==value for name,value in actual.items()), "Phase 0 engine changed"
    assert sha(PHASE0/"configs/default.yaml")==evidence["configuration_sha256"]
    sys.path.insert(1, str(PHASE0/"src"))
    return actual


ENGINE = check()


def payload_evidence():
    source = PARENT/"results/knowledge_transfer"
    summary = json.loads((source/"summary.json").read_text(encoding="utf8"))
    path = source/"timing.csv"
    with path.open(newline="",encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==30
    values = {}
    for model, size, elapsed in (("full","full_bytes","full_serialize_ms"),("light","payload_bytes","serialize_ms")):
        measured = summary["sizes"][size]
        assert {int(r[size]) for r in rows}=={measured}
        time_ms = median(float(r[elapsed]) for r in rows)
        assert abs(time_ms-summary["median_ms"][elapsed])<1e-10
        values[model] = dict(bytes=measured,serialization_s=time_ms/1000)
    assert (values["full"]["bytes"], values["light"]["bytes"]) == (44_872_481,137_825)
    return values, {"timing_sha256":sha(path),"summary_sha256":sha(source/"summary.json")}


PAYLOADS, TIMING = payload_evidence()
