# Phase 2C joint field and reserve game

This experiment reuses the archived Phase 2B potential game and adds the field-first reserve admission in Algorithm 1. Knowledge transfer remains disabled. The original field-only engine defines the A–C comparison paths, and D–G use the same mission physics and task catalogue with event-driven reserve recruitment.

## Reproduction

From the workspace root with the Phase 2B Python dependencies installed, run the following PowerShell commands.

```powershell
Set-Location experiments/kaho_joint_game_v1
python -B -m unittest discover -s tests -v
python -B src/run_joint.py controls
python -B src/run_joint.py development --workers 8
python -B src/run_joint.py freeze
python -B src/run_joint.py evaluation --workers 8
python -B src/run_joint.py floor --workers 6
python -B src/run_joint.py report
```

Repeat the same stage to resume using the per-seed run records in `results/raw/jobs/`. Specify the same `--out` at all stages to reproduce in a separate directory. The archive and protocol hashes are checked before held-out runs. `--workers 1` runs serially when subprocess creation is restricted. Full decision and per-mission metrics are retained for all runs. Compressed physical event traces are retained for the first held-out seed in each setting. The local manuscript PDF was inspected for the audit and simulation requires only the archived implementations.

## Evidence

| Artifact | Location |
| --- | --- |
| Main measured findings | [RESULTS.md](RESULTS.md) |
| Mapping and formal validation | [IMPLEMENTATION_AUDIT.md](IMPLEMENTATION_AUDIT.md), [JOINT_GAME_VALIDATION.md](JOINT_GAME_VALIDATION.md) |
| Opportunity definition and analysis | [MULTIPLAYER_ANALYSIS.md](MULTIPLAYER_ANALYSIS.md), [STATISTICAL_ANALYSIS.md](STATISTICAL_ANALYSIS.md), [LIMITATIONS.md](LIMITATIONS.md) |
| Configuration and freeze | [Protocol](configs/protocol.yaml), [protocol lock](results/protocol_lock.json) |
| Mission metrics and confidence intervals | [Summary](results/summary.csv), [paired intervals](results/raw/paired_intervals.csv) |
| Reproducibility evidence | [Raw records and tests](results/raw/), [vector PDFs and 600 DPI PNGs](results/figures/) |
