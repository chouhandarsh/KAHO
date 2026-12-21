# KAHO Phase 2A multi-helper simulator

This experiment uses a discrete-event Python simulator to validate concurrent surveying, field assistance, and battery-driven retirement inside an operational grid. Each physical UAV flies its own route and can earn work credit only at a confirmed camera or follow-up observation. The simulation uses synthetic geography and runs without Mission Planner, a detector, or a physical vehicle connection.

## Reproduce the results

Run from the workspace root in PowerShell. Use a Python 3.11 environment with the three dependencies in [requirements.txt](requirements.txt).

```powershell
Set-Location experiments/kaho_multihelper_v1
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B src/run_multihelper.py
```

`python -B src/run_multihelper.py --skip-legacy` regenerates Phase 2A evidence using the existing archive replay table. `python -B src/run_multihelper.py --only-legacy` reruns only the disabled-mode checks. Add `--out results_replay` to keep a separate copy. No external service, GPUs, or model training are involved. Archive replay reads the previous Phase 0 and Phase 1 experiment folders. The archived Phase 1 transfer-policy replays also read the original measured payload timing from `D:/IITP/kaho/results/knowledge_transfer/`, located three levels above this experiment directory. Phase 2A controls and pilot runs can be regenerated without those measurements using `--skip-legacy`.

The run verifies the Phase 0 source and configuration against the archival manifest. Controlled inputs are defined in [scenarios.py](src/scenarios.py). The four-grid runs use the Phase 0 default physics, service and camera settings with its mixed-density workload option. Seeds 290–292 each run with and without field assistance. The 10 m horizontal screening distance is a reporting threshold for this experiment.

## Evidence

| Artifact | Contents |
| --- | --- |
| [RESULTS.md](RESULTS.md) | Measured controls, matched comparisons and readiness decision |
| [ARCHITECTURE_AUDIT.md](ARCHITECTURE_AUDIT.md) | Archived source references and the single-holder constraints |
| [MULTIHELPER_IMPLEMENTATION.md](MULTIHELPER_IMPLEMENTATION.md) | State, allocation, timing and energy conventions |
| [SIMULATOR_VALIDATION.md](SIMULATOR_VALIDATION.md) | Validation procedures and evidence boundaries |
| [summary.csv](results/summary.csv) | Mission and task statistics for every new run |
| [raw evidence](results/raw/) | Scenario manifests, compressed JSONL events, test output, integrity metadata and separation intervals |
| [legacy replay table](results/raw/legacy_replay.csv) | Archived event and metric equality by phase and scenario |
| [figures](results/figures/) | Six figures in vector PDF and 600 DPI PNG |
