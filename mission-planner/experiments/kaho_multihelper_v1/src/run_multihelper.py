"""Run the controlled experiments, verify archives, and export Phase 2A evidence."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from datetime import datetime, timezone

import matplotlib
import numpy
import yaml

from evidence import reconcile
from legacy_replay import replay
from phase_bridge import PHASE0_EVIDENCE, ROOT, sha
from plots import render
from scenarios import controls, seeded


def write_csv(path, rows, columns=None):
    with path.open('w', newline='', encoding='utf-8') as stream:
        columns = columns or list(rows[0])
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def execute(case, scenario, output, *, seed=0, **options):
    mission = scenario.run(**options)
    audit, conflicts, legs = reconcile(mission)
    raw = output / 'raw'
    event_path = raw / f'{case}.jsonl.gz'
    mission.log.write(event_path)
    geometry = dict(config=asdict(scenario.config), initial=scenario.initial, field_helpers=mission.helpers,
                    directives={key: asdict(value) for key, value in (mission.directives or {}).items()},
                    nearest_feasible=mission.directives is None, initial_charge_j=scenario.options.get('initial_charge', {}),
                    revocations=scenario.options.get('revocations', []),
                    grids=[asdict(grid) for grid in scenario.world.grids],
                    cells=[asdict(cell) for cell in scenario.world.cells],
                    buildings=[asdict(building) for building in scenario.world.buildings],
                    tasks=[asdict(task) for task in scenario.world.tasks.values()])
    write_json(raw / f'{case}_scenario.json', geometry)
    events = Counter(row['event'] for row in mission.log.rows)
    finished_wu = mission.workload(mission.ledger.completed)
    remaining_wu = mission.workload(key for key in mission.world.tasks if key not in mission.ledger.completed)
    summary = dict(case=case, seed=seed, helpers=mission.helpers, grid_count=len(scenario.world.grids),
                   initial_active=scenario.config.initial_active, physical_uavs=len(mission.vehicles),
                   deadline_s=scenario.config.deadline_s, completed=mission.completion_s is not None,
                   completion_s=mission.completion_s, completed_wu=finished_wu, unfinished_wu=remaining_wu,
                   completed_pct=100 * finished_wu / mission.ledger.total if mission.ledger.total else 100.,
                   observations=audit['observations'], total_tasks=audit['task_count'],
                   covered_area_m2=audit['covered_area_m2'], flight_energy_j=audit['energy_j'],
                   travel_s=sum(u.travel_s for u in mission.vehicles.values()),
                   productive_survey_s=sum(u.survey_s for u in mission.vehicles.values()),
                   sorties=sum(u.sortie for u in mission.vehicles.values()),
                   helper_dispatches=events['helper_dispatch'], helper_arrivals=events['helper_arrival'],
                   helper_rejections=events['helper_rejected'], canceled_helper_arrivals=events['helper_arrival_canceled'],
                   conflicts_over_tasks=events['helper_conflict'], battery_retirements=events['battery_retirement'],
                   replacement_requests=events['replacement_request'], replacement_launches=events['replacement_dispatch'],
                   shortages=events['reserve_shortage'], residual_covered=events['residual_covered'],
                   minimum_horizontal_m=audit['minimum_horizontal_m'], separation_intervals=audit['separation_intervals'],
                   away_from_base_intervals=audit['away_from_base_intervals'], log_sha256=sha(event_path))
    print(f'{case}: {audit["observations"]}/{audit["task_count"]} observations, '
          f'{summary["helper_dispatches"]} helper dispatches', flush=True)
    return mission, audit, conflicts, legs, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=ROOT / 'results', type=Path)
    parser.add_argument('--skip-legacy', action='store_true', help='Regenerate Phase 2A evidence without running archived replays')
    parser.add_argument('--only-legacy', action='store_true', help='Run archived replays without regenerating plots or controls')
    args = parser.parse_args()
    if args.skip_legacy and args.only_legacy:
        parser.error('Use at most one legacy option')
    output = args.out.resolve()
    raw, figures = output / 'raw', output / 'figures'
    raw.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    if not args.skip_legacy:
        cases = replay()
        write_csv(raw / 'legacy_replay.csv', cases)
        print(f'{len(cases)} archived logs and metric rows reproduced in {perf_counter() - started:.2f} s', flush=True)
    if args.only_legacy:
        return
    figures.mkdir(parents=True, exist_ok=True)
    tests = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
                           cwd=ROOT, capture_output=True, text=True)
    (raw / 'tests.log').write_text(tests.stdout + tests.stderr, encoding='utf-8')
    tests.check_returncode()
    missions, motion, audits = {}, {}, {}
    summaries, collisions = [], []

    def run(name, scenario, **options):
        mission, audit, overlaps, legs, summary = execute(name, scenario, output, **options)
        missions[name], motion[name], audits[name] = mission, legs, audit
        summaries.append(summary)
        collisions.extend(dict(case=name, **overlap) for overlap in overlaps)

    scenarios = controls()
    for name, scenario in scenarios.items():
        run(name, scenario)
    for name in ('C', 'D', 'J'):
        run(f'{name}_no_help', scenarios[name], helpers=False)
    for seed in (290, 291, 292):
        scenario = seeded(seed)
        run(f'mixed_{seed}', scenario, seed=seed)
        run(f'mixed_{seed}_no_help', scenario, seed=seed, helpers=False)
    render(figures, missions, motion)
    write_csv(output / 'summary.csv', summaries)
    write_csv(raw / 'trajectory_conflicts.csv', collisions)
    write_json(raw / 'verification.json', dict(cases=audits, overlap_intervals=len(collisions),
               python=platform.python_version(), numpy=numpy.__version__, matplotlib=matplotlib.__version__,
               pyyaml=yaml.__version__, platform=platform.platform(), seeds=[290, 291, 292],
               phase0_configuration_sha256=PHASE0_EVIDENCE['configuration_sha256'],
               phase0_source_sha256=PHASE0_EVIDENCE['source_sha256'],
               source_sha256={str(p.relative_to(ROOT)).replace('\\', '/'): sha(p)
                              for pattern in ('src/*.py', 'tests/*.py') for p in sorted(ROOT.glob(pattern))},
               created_utc=datetime.now(timezone.utc).isoformat(), wall_time_s=perf_counter() - started))
    print(f'Verified {len(summaries)} runs in {perf_counter() - started:.2f} s', flush=True)


if __name__ == '__main__':
    main()
