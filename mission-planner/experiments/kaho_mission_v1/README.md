# KAHO Phase 0 multi-sortie simulator

[Results](RESULTS.md) · [Repository audit](REPOSITORY_AUDIT.md) · [Assumptions](MODEL_ASSUMPTIONS.md) · [Validation](SIMULATOR_VALIDATION.md)

This isolated discrete-event simulator uses a synthetic geographical inventory,
explicit waypoint operations and finite servicing resources. The YAML controls
all physical assumptions and the pilot matrix. The basic route planner can be
replaced through the callable accepted by the mission engine.

## Run

Use Python 3.11 from the `experiments/kaho_mission_v1` directory. The pinned
dependencies are in [requirements.txt](requirements.txt).

```powershell
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B src/run.py --config configs/default.yaml --out results/reproduction
python -B src/visualization.py --out results/reproduction
python -B src/verify.py --out results/reproduction
```

For a quick run use `python -B src/run.py --controls-only --out results/smoke`.
Use distinct output paths for additional runs. The runner refuses to overwrite
an existing run. Completed outputs are under [results](results/).

## Code and evidence

| Components | Purpose |
|---|---|
| [Configuration](src/config.py), [geography](src/geography.py), [cells](src/cells.py), [grids](src/grids.py) | Parameters, seeded maps, tasks, and camera footprint union |
| [Routes](src/routes.py), [UAVs](src/uav.py), [battery](src/battery.py) | Cartesian operations, identity and state, and safe-return checks |
| [Base station](src/base_station.py), [servicing](src/servicing.py) | FIFO dispatch, finite swap bays, spare inventory and charger queue |
| [Mission](src/mission.py), [events](src/event_log.py), [metrics](src/metrics.py) | Discrete-event clock, task continuity, interruption intervals and scorecards |
| [Controls](src/controls.py), [tests](tests/test_simulator.py), [verification](src/verify.py) | Analytical timelines, invariants and independent event reconciliation |
| [Pilot summary](results/summary.csv), [mission rows](results/raw/missions.csv), [control rows](results/raw/controls.csv) | All scenario metrics. Completion time is blank when work is unfinished. |
| [Event logs](results/events/), [provenance](results/raw/configuration_and_provenance.json), [figures](results/figures/) | Gzip JSONL ledgers, run fingerprints, vector PDF and 600-DPI PNG figures |

Each event carries a timestamp, sequence, and where applicable a physical UAV
ID, pack ID, grid, sortie number, position and battery joules. A missed deadline
means unfinished work. Executed late observations have a separate count.
The servicing wait sum uses closed queues and reports queues that never start
separately. The interruption metric sums or censors intervals per grid.
