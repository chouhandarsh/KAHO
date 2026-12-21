# KAHO Phase 2B potential-game evaluation

Phase 2B evaluates own-model field UAV allocation through the operational component of KAHO's exact potential. The experiment uses the archived Phase 2A route, battery, event and servicing primitives and the original Phase 0 default setting alongside five workload or fleet variants. Allocation and all metrics are simulated.

## Reproduce

Run from the workspace root with Python 3.11 and the dependencies in `requirements.txt`.

```powershell
Set-Location experiments/kaho_game_v1
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B src/study.py controls
python -B src/study.py development --workers 8
python -B src/study.py freeze
python -B src/study.py evaluation --workers 8
python -B src/study.py periodic --workers 8
python -B src/study.py report
```

Run the same commands again to resume unfinished batches. `results/raw/jobs/` contains atomic per-seed evidence. `--workers 1` runs serially when subprocesses are restricted. Pass the same `--out results_replay` to each stage to retain an independent output folder. `--limit` is for a separate smoke-test output directory. Evaluation validates the source and protocol lock created after development. The local PDF is only needed for manuscript review. Simulation reproducibility depends on the intact Phase 2A and Phase 0 archives.

## Evidence

| Item | Location |
| --- | --- |
| Main findings | [RESULTS.md](RESULTS.md) |
| Equation and method audit | [GAME_FORMULATION_AUDIT.md](GAME_FORMULATION_AUDIT.md), [THEOREM_VERIFICATION.md](THEOREM_VERIFICATION.md) |
| Study design and boundaries | [CONTROLLED_EXPERIMENTS.md](CONTROLLED_EXPERIMENTS.md), [STATISTICAL_ANALYSIS.md](STATISTICAL_ANALYSIS.md), [LIMITATIONS.md](LIMITATIONS.md) |
| Frozen parameters and implementation | [protocol](configs/protocol.yaml), [freeze record](results/protocol_lock.json), [source](src/) |
| Mission aggregation and statistical intervals | [summary.csv](results/summary.csv), [paired statistics](results/raw/paired_statistics.csv) |
| Equilibria and changes | [equilibria.csv](results/equilibria.csv), [convergence.csv](results/convergence.csv) |
| Data and figures | [raw evidence](results/raw/), [vector PDFs and 600 DPI PNGs](results/figures/) |
