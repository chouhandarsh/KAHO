"""Paired mission-level summaries and auditable report inputs."""
from collections import defaultdict
import csv
from math import fsum
from statistics import mean, median, stdev

import numpy as np

from design import DESIGN
from game_bridge import read_json
from solver import POLICIES
from study import write_csv, write_json


def records(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def values(rows, field):
    return np.array([float(r[field]) for r in rows], dtype=float)


def distribution(data):
    if not len(data):
        return dict(n=0, mean=None, median=None, sd=None, low95=None, high95=None)
    rng = np.random.default_rng(DESIGN['bootstrap_seed'])
    bootstrap = np.mean(data[rng.integers(len(data), size=(DESIGN['bootstrap_replicates'], len(data)))], axis=1)
    interval = np.percentile(bootstrap, [2.5, 97.5]) if len(data) > 1 else (None, None)
    return dict(n=len(data), mean=float(np.mean(data)), median=float(np.median(data)),
                sd=float(np.std(data, ddof=1)) if len(data) > 1 else None,
                low95=float(interval[0]) if interval[0] is not None else None,
                high95=float(interval[1]) if interval[1] is not None else None)


METRICS = ('completed_pct', 'completion_probability_pct', 'unfinished_wu', 'productive_utilization_pct',
           'capped_duration_s', 'energy_j', 'flight_distance_m', 'additional_travel_m', 'field_travel_m',
           'reserve_launches', 'successful_reallocations', 'multi_epochs', 'away_base_intervals', 'coordination_wait_s')


def summaries(missions):
    base = {(r['setting'], r['seed']): float(r['flight_distance_m']) for r in missions if r['policy'] == 'B1'}
    for row in missions:
        row['completion_probability_pct'] = 100. if row['completed'] == 'True' else 0.
        row['additional_travel_m'] = float(row['flight_distance_m']) - base[row['setting'], row['seed']]
    groups = defaultdict(list)
    for row in missions:
        groups[row['split'], row['setting'], row['period_s'], row['policy']].append(row)
    summary = []
    for (split, setting, period, policy), rows in groups.items():
        row = dict(split=split, setting=setting, period_s=period, policy=policy, missions=len(rows),
                   n_completed=sum(r['completed'] == 'True' for r in rows),
                   field_epochs=sum(int(r['field_epochs']) for r in rows), multi_epochs=sum(int(r['multi_epochs']) for r in rows),
                   missions_with_multi_epochs=sum(int(r['multi_epochs']) > 0 for r in rows),
                   total_proximity_intervals=sum(int(r['proximity_intervals']) for r in rows),
                   total_away_base_intervals=sum(int(r['away_base_intervals']) for r in rows))
        for metric in METRICS:
            spread = distribution(values(rows, metric))
            row.update({f'{metric}_{key}': value for key, value in spread.items() if key != 'n'})
        summary.append(row)
    return summary


def paired(missions):
    grouped = defaultdict(dict)
    for row in missions:
        grouped[row['setting']][row['seed'], row['policy'], float(row['period_s'])] = row
    results = []
    for setting, group in grouped.items():
        for reference, period_a, period_b in [(policy, 0., 0.) for policy in POLICIES[:-1]] + [('B5', 60., 60.), ('B6', 60., 0.)]:
            selected = []
            ids = sorted({seed for seed, name, period in group if name == 'B6' and period == period_a})
            for seed in ids:
                if (seed, reference, period_b) in group:
                    selected.append((group[seed, 'B6', period_a], group[seed, reference, period_b]))
            if not selected:
                continue
            for cohort in ('all', 'observed_multi_either'):
                cohort_rows = selected if cohort == 'all' else [(a, b) for a, b in selected
                                                               if int(a['multi_epochs']) or int(b['multi_epochs'])]
                for key in METRICS:
                    data = np.array([float(a[key]) - float(b[key]) for a, b in cohort_rows])
                    results.append(dict(setting=setting, comparison=f'B6-{reference}', period_b6_s=period_a,
                                        period_reference_s=period_b, cohort=cohort, metric=key, **distribution(data),
                                        positive=int(np.sum(data > 1e-9)), negative=int(np.sum(data < -1e-9)),
                                        equal=int(np.sum(np.abs(data) <= 1e-9))))
    return results


def aggregate_primary(missions):
    """Equal weight for the two predeclared primary settings."""
    primary = [k for k, entry in DESIGN['settings'].items() if entry['primary']]
    settings = []
    for name in primary:
        rows = {(r['seed'], r['policy']): float(r['completed_pct']) for r in missions
                if r['setting'] == name and r['period_s'] == '0.0' and r['split'] == 'evaluation'}
        settings.append(np.array([value - rows[seed, 'B5'] for (seed, p), value in rows.items() if p == 'B6']))
    if not all(len(x) for x in settings):
        return None
    rng = np.random.default_rng(DESIGN['bootstrap_seed'])
    means = [np.mean(x[rng.integers(len(x), size=(DESIGN['bootstrap_replicates'], len(x)))], axis=1) for x in settings]
    low, high = np.percentile(np.mean(means, axis=0), [2.5, 97.5])
    return dict(comparison='B6-B5', settings=primary, n=sum(map(len, settings)),
                mean_pp=float(np.mean([np.mean(x) for x in settings])), low95=float(low), high95=float(high))


def diagnostics(epochs, convergence):
    game = [row for row in epochs if row['policy'] == 'B6']
    for row in game:
        if row['equilibrium'] != 'True' or float(row['max_profitable']) > DESIGN['improvement_tolerance']:
            raise AssertionError('An operational B6 epoch lacks verified equilibrium')
    observed = [row for row in game if int(row['helpers']) >= 2]
    moves = [float(row['phi']) - float(row['previous_phi']) for row in convergence if row.get('previous_phi')]
    if any(delta <= DESIGN['improvement_tolerance'] for delta in moves):
        raise AssertionError('A recorded improvement failed to increase the potential')
    gaps = [float(row['final_phi']) - float(row['b5_phi_same_snapshot']) for row in observed
            if row['b5_phi_same_snapshot']]
    sweeps = [int(r['sweeps']) for r in game]
    improvements = [int(r['improvements']) for r in game]
    runtimes = [1000. * float(r['evaluation_seconds']) for r in game]
    return dict(epochs=len(game), multi_epochs=len(observed), max_helpers=max((int(r['helpers']) for r in game), default=0),
                max_identity_residual=max((float(r['max_residual']) for r in game), default=0.),
                max_profitable_deviation=max((float(r['max_profitable']) for r in game), default=0.),
                median_sweeps=median(sweeps) if sweeps else None, max_sweeps=max(sweeps, default=0),
                median_steps=median(improvements) if improvements else None, max_steps=max(improvements, default=0),
                median_runtime_ms=median(runtimes) if runtimes else None, max_runtime_ms=max(runtimes, default=0.),
                multi_same_state_phi_gain_mean=mean(gaps) if gaps else None,
                multi_same_state_positive=sum(x > 1e-12 for x in gaps),
                multi_same_state_zero=sum(abs(x) <= 1e-12 for x in gaps),
                multi_same_state_negative=sum(x < -1e-12 for x in gaps))


def report(output):
    from figures_game import figures

    raw = output / 'raw'
    missions = records(raw / 'evaluation_missions.csv') + records(raw / 'periodic_missions.csv')
    epochs = records(raw / 'evaluation_epochs.csv') + records(raw / 'periodic_epochs.csv')
    controls = records(raw / 'control_equilibria.csv')
    convergence = (records(raw / 'control_convergence.csv') + records(raw / 'evaluation_convergence.csv')
                   + records(raw / 'periodic_convergence.csv'))
    if not missions or not controls:
        raise RuntimeError('Run the evaluation and controls before report generation')
    summary = summaries(missions)
    contrasts = paired(missions)
    write_csv(output / 'summary.csv', summary)
    write_csv(output / 'equilibria.csv', controls + epochs)
    write_csv(output / 'convergence.csv', convergence)
    write_csv(raw / 'paired_statistics.csv', contrasts)
    write_csv(raw / 'scored_missions.csv', missions)
    meta = dict(primary_aggregate=aggregate_primary(missions), controlled_cases=len(controls) // 7,
                controlled_deviations=sum(int(row['deviation_checks']) for row in controls if row['policy'] == 'B7'),
                controlled_max_residual=max(float(row['max_residual']) for row in controls if row['policy'] == 'B7'),
                natural=diagnostics([r for r in epochs if r['split'] == 'evaluation'],
                                    [r for r in convergence if r['split'] == 'evaluation']),
                periodic=diagnostics([r for r in epochs if r['split'] == 'periodic'],
                                     [r for r in convergence if r['split'] == 'periodic']),
                seed_counts={name: read_json(raw / f'{name}_run.json') for name in ('development', 'evaluation', 'periodic')
                             if (raw / f'{name}_run.json').exists()})
    write_json(raw / 'analysis.json', meta)
    figures(output, summary, controls, convergence)
    print(f'Report generated for {len(missions)} mission policy rows and {len(epochs)} decision rows', flush=True)
