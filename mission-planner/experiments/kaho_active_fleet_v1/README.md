# KAHO Phase 1 active fleet validation

[Results](RESULTS.md) · [Equation mapping](EQUATION_MAPPING.md) · [Model audit](MODEL_AUDIT.md) · [Summary CSV](results/summary.csv) · [Figures](results/figures/)

This isolated Python study tests the manuscript's G1–G5 estimates against
static Cartesian lawnmower routes. The buildings are synthetic. The original
manuscript and the earlier detection experiments retain their original locations.

## Reproduce

From the `experiments/kaho_active_fleet_v1` directory, use Python 3.11 and the
versions in [requirements.txt](requirements.txt).

```powershell
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B src/run.py --config configs/default.yaml --out results/reproduction
python -B src/figures.py --out results/reproduction
python -B src/verify.py --repeat results/reproduction
```

The [configuration](configs/default.yaml) fixes the provisional parameters
and seed schedule. Use a new output path for each run. The simulator refuses
an existing raw-output directory. Omit installation when the pinned packages
are already available.

## Output units and keys

| File | Contents |
|---|---|
| [scenarios.csv](results/raw/scenarios.csv) | G2, waypoint and corrected WU totals, G5, exact minimum, and outcomes |
| [grids.csv](results/raw/grids.csv) | Grid and density inputs, workload decomposition, G3, G4, and per-grid minima |
| [fleet_trials.csv](results/raw/fleet_trials.csv) | All active-fleet trials including failures, workload completion, survey and recovery times, and energy |
| [route_trials.csv](results/raw/route_trials.csv) | Per-aircraft assignments, planned feasibility and early returns |
| [waypoints.jsonl.gz](results/raw/waypoints.jsonl.gz) | Planned Cartesian legs and executed time/battery records by scenario and route ID |
| [buildings.csv](results/raw/buildings.csv) | Building coordinates and unique planned follow-ups |
| [run_metadata.json](results/raw/run_metadata.json) | Configuration, environment and source fingerprints |
| [verification.json](results/verification.json) | Test, reproducibility and artifact checks |

WU denotes equivalent seconds of reference survey effort. Time is in seconds
and energy is recorded in joules or watt-hours as labelled. A blank full-mission
completion time means incomplete survey. A blank route minimum means no
feasible cover in the specified class. The trial types distinguish available
fleet budgets from the forced G5 initial grid allocation. Feasibility is exact
only for the [declared static route class](MODEL_AUDIT.md#exact-boundary-and-execution).
