"""Controls, version lock, paired missions and resumable experiment export."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

from joint_bridge import ARCHIVE, PHASE2B, ROOT, read_json, sha
from joint_design import CONFIG, PROTOCOL, joint_control, seeds
from joint_study import play
from solver import TOL, enumerate_game, solve


def write_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def controls(output):
    specs = [(f'f{f}_r{r}', f, r, 'normal') for f, r in ((0, 2), (1, 1), (1, 2), (2, 2), (2, 3), (3, 3))]
    specs.extend([('covered', 1, 2, 'covered'), ('deadline', 1, 2, 'deadline')])
    records, steps = [], []
    for case, number_field, number_reserve, mode in specs:
        plan = joint_control(number_field, number_reserve, mode)
        epoch = plan.view
        g = solve(epoch)
        f = solve(epoch, 'B5')
        oracle, outcomes = enumerate_game(joint_control(number_field, number_reserve, mode).view)
        assert g.profile in oracle['equilibria'] and oracle['residual'] <= TOL and g.maximum_profitable <= TOL
        assert g.phi >= f.phi - TOL and len({move.profile for move in g.moves}) == len(g.moves)
        records.append(dict(case=case, field_available=number_field, ready_reserves=number_reserve,
                            admitted=len(plan.admitted), eligible=sum(len(a) > 1 for a in epoch.actions),
                            trial='|'.join(map(str, plan.trial.profile)), marginal='|'.join(map(str, f.profile)),
                            equilibrium='|'.join(map(str, g.profile)), optimum='|'.join(map(str, oracle['best'])),
                            potential_G=g.phi, potential_F=f.phi, potential_H=oracle['phi'], gap=oracle['phi']-g.phi,
                            feasible=oracle['feasible'], equilibria=len(oracle['equilibria']),
                            deviation_checks=oracle['deviations'], identity_residual=oracle['residual'],
                            max_terminal_deviation=g.maximum_profitable, sweeps=g.sweeps, moves=len(g.moves),
                            seconds_G=g.seconds, seconds_H=oracle['seconds']))
        steps.append(dict(case=case, step=0, phi=0.))
        steps.extend(dict(case=case, step=i, **asdict(move)) for i, move in enumerate(g.moves, 1))
        write_json(output / 'raw' / f'control_{case}.json', dict(field=plan.field, admitted=plan.admitted,
                   horizon=epoch.epoch.horizon, reference=epoch.epoch.reference,
                   residual=plan.trial_schedule.residual, actions=epoch.actions,
                   players=[asdict(epoch.epoch.players[uid]) for uid in epoch.ids], oracle=oracle,
                   profiles=[dict(actions=profile, phi=phi) for profile, phi in outcomes.items()]))
        print(f'{case}: {oracle["feasible"]} feasible profiles, gap {oracle["phi"]-g.phi:.6f}', flush=True)
    write_csv(output / 'raw/control_equilibria.csv', records)
    write_csv(output / 'raw/control_steps.csv', steps)


def archive_audit(output):
    from collections import defaultdict
    from statistics import median

    by_mission = defaultdict(list)
    path = PHASE2B / 'results/raw/evaluation_epochs.csv'
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['policy'] == 'B6':
                by_mission[row['setting'], row['seed']].append((float(row['time_s']), int(row['helpers'])))
    gaps = []
    for epochs in by_mission.values():
        epochs.sort()
        gaps.extend(b[0] - a[0] for a, b in zip(epochs, epochs[1:]))
    with (PHASE2B / 'results/raw/evaluation_missions.csv').open(newline='', encoding='utf-8') as stream:
        missions = [r for r in csv.DictReader(stream) if r['policy'] in ('B5', 'B6')]
    paired = {(r['setting'], r['seed'], r['policy']): r['event_trace_sha256'] for r in missions}
    checks = sum(paired[j, s, 'B5'] == value for (j, s, p), value in paired.items() if p == 'B6')
    write_json(output / 'raw/phase2b_audit.json', dict(archive_sha256=sha(path), epochs=sum(map(len, by_mission.values())),
               multi_field_epochs=sum(n > 1 for values in by_mission.values() for _, n in values),
               observed_missions=len(by_mission), consecutive_gaps=len(gaps), exact_same_time=sum(gap == 0 for gap in gaps),
               minimum_gap_s=min(gaps), median_gap_s=median(gaps), within_1s=sum(gap < 1. for gap in gaps),
               within_60s=sum(gap <= 60. for gap in gaps), identical_b5_b6=checks))


def lock(output, create=False):
    state = dict(protocol_sha256=sha(CONFIG), phase2b_source_sha256=ARCHIVE,
                 sources={path.name: sha(path) for path in sorted((ROOT / 'src').glob('*.py'))
                          if path.name != 'joint_report.py'})
    path = output / 'protocol_lock.json'
    if path.exists():
        stored = read_json(path)
        if any(stored[key] != value for key, value in state.items()):
            raise RuntimeError('Protocol or code changed after freeze')
    elif create:
        dev = read_json(output / 'raw/development_run.json')
        if dev['seeds'] != len(list(seeds('development'))):
            raise RuntimeError('Complete the development scenarios before freezing')
        write_json(path, dict(**state, frozen_utc=datetime.now(timezone.utc).isoformat()))
    else:
        raise RuntimeError('Run freeze before held-out evaluation')


def save(path, traces, result):
    missions, epochs, steps, examples = result
    trace_index = []
    for example in examples:
        name = f'{path.stem}_{example["trace_leader"]}.json.gz'
        target = traces / name
        with gzip.open(target, 'wt', encoding='utf-8', compresslevel=4) as stream:
            json.dump(example, stream, separators=(',', ':'))
        trace_index.append(dict(trace=name, sha256=sha(target), policies=example['policies']))
    write_json(path, (missions, epochs, steps, trace_index))


def batch(output, split, workers):
    raw = output / 'raw'
    cache, traces = raw / 'jobs', raw / 'traces'
    cache.mkdir(exist_ok=True)
    traces.mkdir(exist_ok=True)
    jobs = [(cache / f'{split}_{name}_{seed}.json', (split, name, seed)) for name, seed in seeds(split)]
    missing = [(p, j) for p, j in jobs if not p.exists()]
    started = perf_counter()
    if workers == 1:
        for path, job in missing:
            save(path, traces, play(job))
    elif missing:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(play, job): path for path, job in missing}
            for done, future in enumerate(as_completed(pending), 1):
                save(pending[future], traces, future.result())
                if done in (1, len(missing)) or done % 10 == 0:
                    print(f'{split}: completed {done}/{len(missing)} new seeds', flush=True)
    missions, epochs, steps, trace_index = [], [], [], []
    for path, job in jobs:
        a, b, c, d = read_json(path)
        missions.extend(a)
        epochs.extend(b)
        steps.extend(c)
        trace_index.extend(dict(setting=job[1], seed=job[2], **entry) for entry in d)
    write_csv(raw / f'{split}_missions.csv', missions)
    write_csv(raw / f'{split}_epochs.csv', epochs)
    write_csv(raw / f'{split}_steps.csv', steps)
    write_json(raw / f'{split}_trace_index.json', trace_index)
    seconds = perf_counter() - started
    write_json(raw / f'{split}_run.json', dict(seeds=len(jobs), policy_rows=len(missions), newly_run=len(missing),
               seconds=seconds, workers=workers, protocol_sha256=sha(CONFIG)))
    print(f'{split}: {len(jobs)} missions and {len(missions)} policy rows, {seconds:.1f} seconds', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('controls', 'development', 'freeze', 'evaluation', 'floor', 'report'))
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    output = args.out.resolve()
    (output / 'raw').mkdir(parents=True, exist_ok=True)
    if args.stage == 'controls':
        controls(output)
        archive_audit(output)
    elif args.stage == 'freeze':
        lock(output, create=True)
    elif args.stage == 'report':
        from joint_report import report

        report(output)
    else:
        if args.stage != 'development':
            lock(output)
        batch(output, args.stage, args.workers)


if __name__ == '__main__':
    main()
