"""Paired mission analysis and publication figures for the frozen study."""
from collections import defaultdict
import csv
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from joint_bridge import read_json
from joint_design import PROTOCOL
from run_joint import write_csv, write_json


LABELS = dict(default='Default', low_uniform='Low uniform', mixed_density='Mixed density', clustered='Clustered',
              heterogeneous='Heterogeneous', short_three_active='Short deadline', no_initial_reserve='No initial reserve',
              more_reserves_dense='Dense, 4 reserves', six_grids='Six grids', limited_service='Limited service')
POLICY_LABEL = dict(A='Static', B='Field marginal', C='Field game', D='Joint nearest', E='Joint max work',
                    F='Joint marginal', G='Joint game')
COLORS = ('#545454', '#CC79A7', '#56B4E9', '#E69F00', '#B65000', '#009E73', '#0072B2')
METRICS = ('completed_pct', 'completion_pct', 'unfinished_wu', 'productive_uav_s', 'productive_utilization_pct',
           'capped_duration_s', 'energy_j', 'mandatory_launches', 'proactive_launches', 'all_reserve_launches',
           'reserve_shortages', 'mandatory_requests', 'retirements', 'proactive_retirements',
           'shortages_with_proactive_away', 'proximity_intervals', 'away_base_intervals', 'epoch_solver_s',
           'recruitment_s', 'multi_player_epochs')


def rows(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def spread(values):
    data = np.asarray(values, dtype=float)
    n = len(data)
    result = dict(n=n, mean=None, median=None, sd=None, low95=None, high95=None)
    if n:
        result.update(mean=float(data.mean()), median=float(np.median(data)))
    if n >= 2:
        rng = np.random.default_rng(PROTOCOL['bootstrap_seed'])
        means = np.mean(data[rng.integers(n, size=(PROTOCOL['bootstrap_replicates'], n))], axis=1)
        a, b = np.percentile(means, [2.5, 97.5])
        result.update(sd=float(data.std(ddof=1)), low95=float(a), high95=float(b))
    return result


def numeric(records):
    for record in records:
        record['completion_pct'] = 100. if record['completed'] == 'True' else 0.
        record['all_reserve_launches'] = int(record['mandatory_launches']) + int(record['proactive_launches'])
    return records


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[r['split'], r['setting'], r['policy']].append(r)
    summary = []
    for (split, setting, policy), group in groups.items():
        row = dict(split=split, setting=setting, policy=policy, missions=len(group))
        for key in ('epochs', 'single_helper_epochs', 'multi_player_epochs', 'multi_field_epochs', 'field_reserve_epochs',
                    'multi_reserve_epochs', 'competitive_epochs', 'total_eligible', 'field_reassessments', 'post_first_sweep',
                    'decisions_changed_vs_F'):
            row[key] = sum(int(r[key]) for r in group)
        row['mean_eligible_per_epoch'] = row['total_eligible'] / row['epochs'] if row['epochs'] else None
        row['missions_with_multi_player'] = sum(int(r['multi_player_epochs']) > 0 for r in group)
        for metric in METRICS:
            for suffix, value in spread([float(r[metric]) for r in group]).items():
                if suffix != 'n':
                    row[f'{metric}_{suffix}'] = value
        summary.append(row)
    return summary


def contrasts(records):
    index = {(r['split'], r['setting'], r['seed'], r['policy']): r for r in records}
    comparisons = [('evaluation', 'G', p, f'G-{p}') for p in 'ABCDEF'] + [('evaluation', 'F', 'B', 'F-B'),
                                                                         ('floor', 'G', 'G', 'floor0-floor1')]
    output = []
    for setting in PROTOCOL['settings']:
        for split, current, reference, contrast in comparisons:
            pairs = [(r, index['evaluation', j, seed, reference]) for (partition, j, seed, policy), r in index.items()
                     if partition == split and j == setting and policy == current and ('evaluation', j, seed, reference) in index]
            if not pairs:
                continue
            for cohort in ('all', 'observed_multi_either'):
                sample = pairs if cohort == 'all' else [(a, b) for a, b in pairs
                                                        if int(a['multi_player_epochs']) or int(b['multi_player_epochs'])]
                for metric in METRICS:
                    data = [float(a[metric]) - float(b[metric]) for a, b in sample]
                    output.append(dict(setting=setting, contrast=contrast, cohort=cohort, metric=metric,
                                       **spread(data), positive=sum(x > 1e-9 for x in data),
                                       negative=sum(x < -1e-9 for x in data), ties=sum(abs(x) <= 1e-9 for x in data)))
    return output


def primary_stratified(records, cohort):
    groups = []
    for setting in PROTOCOL['primary']:
        index = {(r['seed'], r['policy']): r for r in records if r['setting'] == setting and r['split'] == 'evaluation'}
        pairs = [(r, index[k, 'F']) for (k, policy), r in index.items() if policy == 'G']
        group = np.array([float(a['completed_pct']) - float(b['completed_pct']) for a, b in pairs
                          if cohort == 'all' or int(a['multi_player_epochs']) or int(b['multi_player_epochs'])])
        groups.append(group)
    sizes = [len(group) for group in groups]
    out = dict(cohort=cohort, sizes=sizes, mean_pp=None, low95=None, high95=None)
    if all(sizes):
        out['mean_pp'] = float(np.mean([group.mean() for group in groups]))
    if min(sizes) >= 2:
        rng = np.random.default_rng(PROTOCOL['bootstrap_seed'])
        draws = [np.mean(group[rng.integers(len(group), size=(PROTOCOL['bootstrap_replicates'], len(group)))], axis=1)
                 for group in groups]
        a, b = np.percentile(np.mean(draws, axis=0), [2.5, 97.5])
        out.update(low95=float(a), high95=float(b))
    return out


def audit(epochs):
    game = [row for row in epochs if row['policy'] == 'G']
    assert game and all(row['equilibrium'] == 'True' and float(row['terminal_deviation']) <= 1e-12 for row in game)
    accepted = [[int(x) for x in row['profile'].split('|') if x] for row in game]
    pairs = [(sum(k > 0 for k in actions[:int(row['field_available'])]),
              sum(k > 0 for k in actions[int(row['field_available']):])) for actions, row in zip(accepted, game)]
    multi = [row for row in game if int(row['eligible']) > 1]
    changed = [row for row in game if row['differs_F_same_state'] == 'True']
    assert len(changed) == sum(row['post_first_sweep'] == 'True' for row in game)
    return dict(epochs=len(game), no_eligible=sum(int(r['eligible']) == 0 for r in game),
                one_eligible=sum(int(r['eligible']) == 1 for r in game), multiplayer=len(multi),
                multiple_field=sum(int(r['field_eligible']) > 1 for r in game),
                field_reserve=sum(int(r['field_eligible']) > 0 and int(r['reserve_admitted']) > 0 for r in game),
                multiple_reserves=sum(int(r['reserve_admitted']) > 1 for r in game),
                reserve_only=sum(int(r['eligible']) > 1 and int(r['field_eligible']) == 0 for r in game),
                competitive=sum(r['shared_target'] == 'True' for r in game),
                multiple_deficit=sum(int(r['field_trial_deficit_grids']) > 1 for r in game),
                both_roles_selected=sum(f > 0 and g > 0 for f, g in pairs),
                multiple_reserves_selected=sum(g > 1 for f, g in pairs),
                field_reassessed=sum(r['field_change_after_admission'] == 'True' for r in game),
                changed=len(changed), max_potential_gain=max((float(r['gain_over_F_same_state']) for r in game), default=0.),
                max_identity_residual=max(float(r['identity_residual']) for r in game),
                max_terminal_deviation=max(float(r['terminal_deviation']) for r in game),
                max_moves=max(int(r['moves']) for r in game), max_sweeps=max(int(r['sweeps']) for r in game),
                median_solver_ms=1000*median(float(r['solver_s']) for r in game),
                median_recruitment_ms=1000*median(float(r['recruitment_s']) for r in game),
                oracle_cases=sum(bool(r['oracle_gap']) for r in game),
                max_sampled_oracle_gap=max((float(r['oracle_gap']) for r in game if r['oracle_gap']), default=0.),
                max_eligible=max(int(r['eligible']) for r in game))


def plot(out, name, draw, *, width=3.48, height=2.56):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8., 'legend.fontsize': 7., 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(width, height), layout='constrained')
    draw(ax)
    fig.savefig(out / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(out / f'{name}.png', dpi=600)
    plt.close(fig)


def figures(output, summary, pairs, controls, steps, epochs):
    out = output / 'figures'
    out.mkdir(exist_ok=True)
    index = {(r['setting'], r['policy']): r for r in summary if r['split'] == 'evaluation'}
    settings = list(LABELS)

    def potential(ax):
        chosen = [r['case'] for r in controls if r['case'] not in ('covered', 'deadline')]
        for case, color in zip(chosen, COLORS):
            seq = [r for r in steps if r['case'] == case]
            label = case.replace('f', '').replace('_r', ' field + ') + ' reserve'
            ax.plot([int(r['step']) for r in seq], [float(r['phi']) for r in seq], '.-', lw=1.1, color=color, label=label)
        ax.set(xlabel='Accepted best-response updates', ylabel='Normalized mission potential')
        ax.legend(frameon=False, ncols=2)
        ax.grid(axis='y', alpha=.2)

    def completion(ax):
        markers = ('o', 'v', 's', 'P', 'X', 'D', '^')
        for k, (name, color, marker) in enumerate(zip(POLICY_LABEL, COLORS, markers)):
            group = [index[j, name] for j in settings]
            y = [r['completed_pct_mean'] for r in group]
            elo = [v-r['completed_pct_low95'] for v, r in zip(y, group)]
            ehi = [r['completed_pct_high95']-v for v, r in zip(y, group)]
            ax.errorbar(np.arange(len(settings)) + (k-3)*.11, y, yerr=np.maximum(0, [elo, ehi]), color=color,
                        fmt=marker, capsize=1.4, lw=.65, ms=4.0, label=f'{name} {POLICY_LABEL[name]}')
        ax.set(xticks=range(len(settings)), xticklabels=LABELS.values(), ylabel='Deadline workload completed (%)', ylim=(0,105))
        ax.tick_params(axis='x', rotation=29)
        ax.legend(frameon=False, ncols=4, loc='lower center', bbox_to_anchor=(.5, 1.01))
        ax.grid(axis='y', alpha=.2)

    def opportunities(ax):
        group = [index[j, 'G'] for j in settings]
        for offset, name, color, display in ((-.23, 'multi_player_epochs', COLORS[6], 'Any multi-player'),
                                              (0., 'field_reserve_epochs', COLORS[4], 'Field plus reserve'),
                                              (.23, 'multi_reserve_epochs', COLORS[5], 'Multiple reserves')):
            ax.bar(np.arange(len(settings))+offset, [100*r[name]/r['epochs'] for r in group], width=.22,
                   color=color, label=display)
        ax.set(xticks=range(len(settings)), xticklabels=LABELS.values(), ylabel='Share of review epochs (%)')
        ax.tick_params(axis='x', rotation=29)
        ax.legend(frameon=False, ncols=3, loc='lower center', bbox_to_anchor=(.5, 1.01))
        ax.grid(axis='y', alpha=.2)

    def effect(ax):
        for cohort, offset, color, label in (('all', -.15, COLORS[6], 'All matched missions'),
                                              ('observed_multi_either', .15, COLORS[4], 'Multi-player opportunity')):
            group = {r['setting']: r for r in pairs if r['cohort'] == cohort and r['contrast'] == 'G-F'
                     and r['metric'] == 'completed_pct' and r['n']}
            for j, setting in enumerate(settings):
                if setting not in group:
                    continue
                r = group[setting]
                low, high = r['low95'], r['high95']
                y = r['mean']
                ax.errorbar(j+offset, y, yerr=[[max(0, y-low)], [max(0, high-y)]] if low is not None else None,
                            color=color, fmt='o', capsize=2, lw=.8, ms=3.8)
            ax.plot([], [], 'o', ms=4, color=color, label=label)
        ax.axhline(0, color='.4', lw=.7, ls='--')
        ax.set(xticks=range(len(settings)), xticklabels=LABELS.values(), ylabel='G minus F workload (pp)')
        ax.tick_params(axis='x', rotation=29)
        ax.legend(frameon=False, ncols=2, loc='lower center', bbox_to_anchor=(.5, 1.01))

    def shortages(ax):
        for k, setting in enumerate(settings, 1):
            point = next(r for r in pairs if r['setting'] == setting and r['contrast'] == 'G-C'
                         and r['metric'] == 'reserve_shortages' and r['cohort'] == 'all')
            ax.errorbar(index[setting, 'G']['proactive_launches_mean'], point['mean'],
                        yerr=[[point['mean']-point['low95']], [point['high95']-point['mean']]], color=COLORS[(k-1)%len(COLORS)],
                        fmt='o', ms=4, capsize=2, lw=.75, label=f'{k} {LABELS[setting]}')
        ax.axhline(0, color='.4', lw=.7, ls='--')
        ax.set(xlabel='Mean proactive launches per mission (G)', ylabel='Paired shortage change (G − C)')
        ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1, 1))

    def gaps(ax):
        selected = [r for r in controls if r['case'] not in ('covered', 'deadline')]
        observed = [float(r['oracle_gap']) for r in epochs if r.get('oracle_gap') and r['policy'] == 'G']
        labels = [r['case'].replace('f','').replace('_r','+') for r in selected] + ['Mission\nsample']
        for k,r in enumerate(selected):
            gap = float(r['gap'])
            ax.vlines(k, 0, gap, color=COLORS[6], lw=1.4)
            ax.scatter(k, gap, s=20, color=COLORS[6], zorder=3, clip_on=False)
        if observed:
            ax.scatter(np.full(len(observed), len(selected)), observed, s=19, marker='D', color=COLORS[4], clip_on=False)
        ax.set(xlabel='Controlled field + reserve players and sampled epochs', ylabel='Gap to exhaustive optimum',
               xticks=range(len(labels)), xticklabels=labels)
        ax.grid(axis='y', alpha=.2)

    plot(out, '01_potential_by_iteration', potential)
    plot(out, '02_workload_by_policy', completion, width=7.05, height=3.2)
    plot(out, '03_multiplayer_opportunities', opportunities, width=7.05, height=3.12)
    plot(out, '04_game_vs_marginal_greedy', effect, width=7.05, height=3.0)
    plot(out, '05_recruitment_and_shortages', shortages, width=5.4, height=2.8)
    plot(out, '06_equilibrium_gaps', gaps, width=4.2)


def report(output):
    raw = output / 'raw'
    records = numeric(rows(raw / 'evaluation_missions.csv') + rows(raw / 'floor_missions.csv'))
    epochs = rows(raw / 'evaluation_epochs.csv') + rows(raw / 'floor_epochs.csv')
    controls, steps = rows(raw / 'control_equilibria.csv'), rows(raw / 'control_steps.csv')
    assert len(records) == 7*sum(row['seeds'] for row in PROTOCOL['settings'].values()) + PROTOCOL['floor_sensitivity_seeds']
    summary = summarize(records)
    pairs = contrasts(records)
    main = audit([row for row in epochs if row['split'] == 'evaluation'])
    floor = audit([row for row in epochs if row['split'] == 'floor'])
    write_csv(output / 'summary.csv', summary)
    write_csv(raw / 'paired_intervals.csv', pairs)
    write_json(raw / 'analysis.json', dict(primary=[primary_stratified(records, cohort) for cohort in ('all', 'observed_multi_either')],
               natural=main, floor_sensitivity=floor, control_checks=sum(int(row['deviation_checks']) for row in controls),
               control_max_residual=max(float(row['identity_residual']) for row in controls),
               controls=len(controls), audit_phase2b=read_json(raw / 'phase2b_audit.json'),
               stage_runs={tag: read_json(raw / f'{tag}_run.json') for tag in ('development', 'evaluation', 'floor')}))
    figures(output, summary, pairs, controls, steps, epochs)
    print(f'Generated summaries and six figures from {len(records)} policy rows and {len(epochs)} decision rows', flush=True)
