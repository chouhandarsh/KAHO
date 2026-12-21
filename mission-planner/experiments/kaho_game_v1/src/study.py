"""Run Phase 2B controls and resumable paired mission batches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import permutations
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

from design import CONFIG, DESIGN, decision_control, settings
from forecast_game import Score
from game_bridge import ARCHIVE, ROOT, read_json, sha
from mission_study import matched
from solver import POLICIES, TOL, enumerate_game, solve


OUTPUT = ROOT / 'results'


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def write_csv(path, rows, columns=None):
    if not rows and columns is None:
        return
    fields = columns or list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def check_matching(epoch, feasible):
    """Independently enumerate slot permutations on bounded controls."""
    for profile in feasible:
        total = 0.
        for target, grid in epoch.grids.items():
            ids = [uid for uid, grid_id in zip(epoch.ids, profile) if grid_id == target]
            best = None
            for slots in permutations(range(len(grid.slots)), len(ids)):
                edges = [grid.edge(uid, ix) for uid, ix in zip(ids, slots)]
                if any(score is None for score in edges):
                    continue
                mask = sum(1 << ix for ix in slots)
                score = grid.incumbent_score(mask) + sum(edges, Score())
                baseline = grid.incumbent_score(0)
                phi = epoch.weights.potential(score.q - baseline.q, score.area - baseline.area, 0.,
                                              epoch.horizon, epoch.reference)
                best = phi if best is None else max(best, phi)
            if best is None:
                raise AssertionError('Independent slot enumeration found an infeasible chosen profile')
            total += best
        if abs(total - feasible[profile]) > TOL:
            raise AssertionError('Independent slot enumeration differs from matching')


def controlled(output):
    all_controls = [('agents', n) for n in (1, 2, 3, 4, 6, 8)] + [('unreachable', 3), ('no_benefit', 3), ('imbalance', 4)]
    rows, convergence = [], []
    for name, count in all_controls:
        case = f'{name}_{count}'
        epoch = decision_control(name, count)
        answer = solve(epoch)
        enumerated, feasible = enumerate_game(decision_control(name, count))
        if count <= 4:
            check_matching(epoch, feasible)
        if answer.profile not in enumerated['equilibria']:
            raise AssertionError('Solver profile is absent from the independently enumerated equilibria')
        metadata = dict(helpers=count, t_s=epoch.flight.now, horizon_s=epoch.horizon, reference_wu=epoch.reference,
                        players=[asdict(c) for c in epoch.players.values()], actions=epoch.actions,
                        grids={j: dict(work_wu=g.work, slots=[asdict(s) for s in g.slots],
                                       incumbents=[asdict(c) for c in g.incumbents], pending=g.pending)
                               for j, g in epoch.grids.items()}, enumeration=enumerated,
                        profiles=[dict(actions=p, phi=phi) for p, phi in feasible.items()])
        write_json(output / 'raw' / f'control_{case}.json', metadata)
        for policy in (*POLICIES, 'B7'):
            if policy == 'B6':
                selected = answer
            elif policy != 'B7':
                selected = solve(decision_control(name, count), policy, seed=412684)
            else:
                selected = None
            profile = selected.profile if selected else enumerated['best']
            result = epoch.evaluate(profile)
            rows.append(dict(split='control', setting=case, helpers=count, policy=policy, profile='|'.join(map(str, profile)),
                             initial_phi=0., final_phi=result.phi, delta_q=result.delta_q, delta_area_wu_s=result.delta_area,
                             oracle_phi=enumerated['phi'], optimality_gap=enumerated['phi'] - result.phi,
                             feasible_profiles=enumerated['feasible'], equilibria=len(enumerated['equilibria']),
                             worst_equilibrium_phi=enumerated['worst_equilibrium_phi'],
                             sweeps=selected.sweeps if selected else 0, improvements=len(selected.moves) if selected else 0,
                             deviation_checks=selected.deviation_checks if selected else enumerated['deviations'],
                             max_residual=selected.maximum_residual if selected else enumerated['residual'],
                             max_profitable=selected.maximum_profitable if selected else 0.,
                             equilibrium=profile in enumerated['equilibria'],
                             evaluation_seconds=selected.seconds if selected else enumerated['seconds'],
                             slot_permutations_checked=count <= 4))
        convergence.append(dict(split='control', setting=case, policy='B6', helpers=count, step=0, phi=0.))
        for step, move in enumerate(answer.moves, 1):
            convergence.append(dict(split='control', setting=case, policy='B6', helpers=count, step=step,
                                    **(asdict(move) | {'profile': '|'.join(map(str, move.profile))})))
        print(f'{case}: {enumerated["feasible"]} feasible profiles, gap {enumerated["phi"] - answer.phi:.6f}', flush=True)
    write_csv(output / 'raw/control_equilibria.csv', rows)
    write_csv(output / 'raw/control_convergence.csv', convergence)


def current_lock():
    return dict(protocol_sha256=sha(CONFIG), phase2a_source_sha256=ARCHIVE,
                source_sha256={str(p.relative_to(ROOT)).replace('\\', '/'): sha(p)
                               for p in sorted((ROOT / 'src').glob('*.py'))
                               if p.name not in ('report_game.py', 'figures_game.py')})


def freeze(output):
    path = output / 'protocol_lock.json'
    state = current_lock()
    if path.exists():
        prior = read_json(path)
        if any(prior[k] != v for k, v in state.items()):
            raise RuntimeError('The frozen protocol or implementation changed. Use a new output directory.')
    else:
        write_json(path, dict(**state, frozen_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version()))


def run_batch(output, split, workers, limit):
    cache = output / 'raw' / 'jobs'
    cache.mkdir(exist_ok=True)
    traces = output / 'raw' / 'traces'
    traces.mkdir(exist_ok=True)
    if split == 'periodic':
        name = DESIGN['periodic_setting']
        selected = [(key, seed) for key, seed in settings('evaluation') if key == name][:DESIGN['periodic_seeds']]
    else:
        selected = list(settings(split))
    if limit is not None:
        selected = selected[:limit]
    first = dict(reversed(selected))
    missing = []
    jobs = []
    for name, seed in selected:
        period = DESIGN['periodic_seconds'] if split == 'periodic' else 0.
        job = split, name, seed, period, str(traces) if split != 'development' and seed == first[name] else None
        path = cache / f'{split}_{name}_{seed}.json'
        jobs.append(path)
        if not path.exists():
            missing.append((path, job))
    started = perf_counter()
    if workers == 1:
        for done, (path, job) in enumerate(missing, 1):
            write_json(path, matched(job))
    elif missing:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done, ((path, _), result) in enumerate(zip(missing, pool.map(matched, (job for _, job in missing)), strict=True), 1):
                write_json(path, result)
                if done in (1, len(missing)) or done % 15 == 0:
                    print(f'{split}: completed {done}/{len(missing)} new seeds', flush=True)
    missions, epoch_rows, traces_index, convergence = [], [], [], []
    for path in jobs:
        a, b, c, d = read_json(path)
        missions.extend(a)
        epoch_rows.extend(b)
        traces_index.extend(c)
        convergence.extend(d)
    destination = output / 'raw'
    write_csv(destination / f'{split}_missions.csv', missions)
    write_csv(destination / f'{split}_epochs.csv', epoch_rows)
    write_csv(destination / f'{split}_convergence.csv', convergence)
    write_json(destination / f'{split}_traces.json', traces_index)
    meta = dict(split=split, seeds=len(jobs), newly_run=len(missing), policies=len(missions), wall_time_s=perf_counter()-started,
                workers=workers, protocol_sha256=sha(CONFIG))
    write_json(destination / f'{split}_run.json', meta)
    print(f'{split}: verified {len(missions)} policy runs in {meta["wall_time_s"]:.2f} s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('controls', 'development', 'freeze', 'evaluation', 'periodic', 'report'))
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument('--limit', type=int, help='Smoke tests only, use a separate output directory')
    args = parser.parse_args()
    output = args.out.resolve()
    (output / 'raw').mkdir(parents=True, exist_ok=True)
    if args.mode == 'controls':
        controlled(output)
    elif args.mode == 'freeze':
        meta = read_json(output / 'raw/development_run.json')
        if meta['seeds'] != sum(1 for _ in settings('development')):
            raise RuntimeError('Complete the prescribed development batch before freezing')
        freeze(output)
    elif args.mode == 'report':
        from report_game import report
        report(output)
    else:
        if args.mode in ('evaluation', 'periodic'):
            if not (output / 'protocol_lock.json').exists():
                raise RuntimeError('Freeze the development configuration before running held-out missions')
            freeze(output)
        run_batch(output, args.mode, args.workers, args.limit)


if __name__ == '__main__':
    main()
