"""IEEE-sized figures built from the verified tables and representative event traces."""
from collections import defaultdict
import gzip
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from game_bridge import read_json
from solver import POLICIES


COLORS = ('#595959', '#CC79A7', '#56B4E9', '#E69F00', '#009E73', '#0072B2')
MARKERS = ('o', 's', 'v', 'P', 'D', '^')
SIZES = (1, 2, 3, 4, 6, 8)
LABELS = ('Static', 'Random', 'Nearest', 'Max workload', 'Marginal', 'Potential game')
SETTINGS = {'default': 'Default', 'low_uniform': 'Low uniform', 'mixed_density': 'Mixed',
            'clustered': 'Clustered', 'heterogeneous': 'Strong heterogeneity', 'short_three_active': 'Short, 3 active'}


def export(out, name, draw, width=3.48, height=2.42):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'legend.fontsize': 7,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(width, height), layout='constrained')
    draw(ax)
    fig.savefig(out / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(out / f'{name}.png', dpi=600)
    plt.close(fig)


def convergence_chart(ax, rows):
    for helpers, color, marker in zip(SIZES, COLORS, MARKERS):
        points = [r for r in rows if r.get('setting') == f'agents_{helpers}']
        ax.plot([int(r['step']) for r in points], [float(r['phi']) for r in points], color=color, marker=marker,
                lw=1.05, ms=3.4, label=f'{helpers} helpers' if helpers > 1 else '1 helper')
    ax.set(xlabel='Accepted best-response updates', ylabel='Mission potential')
    ax.grid(axis='y', alpha=.23)
    ax.legend(frameon=False, fontsize=6.6, loc='upper left', ncols=2)


def workload_chart(ax, summary):
    groups = {key: i for i, key in enumerate(SETTINGS)}
    for index, (policy, color, marker, label) in enumerate(zip(POLICIES, COLORS, MARKERS, LABELS)):
        rows = [r for r in summary if r['split'] == 'evaluation' and r['policy'] == policy]
        xs = [groups[r['setting']] + (index - 2.5) * .115 for r in rows]
        ys = [r['completed_pct_mean'] for r in rows]
        lower = [y - r['completed_pct_low95'] for y, r in zip(ys, rows)]
        upper = [r['completed_pct_high95'] - y for y, r in zip(ys, rows)]
        ax.errorbar(xs, ys, yerr=np.maximum(0, [lower, upper]), fmt=marker, color=color, label=f'{policy} {label}',
                    ms=4.2, elinewidth=.8, capsize=1.8, mew=.45)
    ax.set(ylabel='Workload completed by deadline (%)', xticks=list(groups.values()),
           xticklabels=[SETTINGS[key] for key in groups], ylim=(0, 105))
    ax.grid(axis='y', alpha=.23)
    ax.legend(frameon=False, ncols=3, loc='lower center', bbox_to_anchor=(.5, 1.01))


def control_rows(controls, policy):
    return [next(r for r in controls if r['policy'] == policy and r['setting'] == f'agents_{n}') for n in SIZES]


def gap_chart(ax, controls):
    for offset, policy, color, label in ((-.16, 'B5', COLORS[4], 'Marginal greedy'), (.16, 'B6', COLORS[5], 'Potential game')):
        table = control_rows(controls, policy)
        x = np.arange(len(table)) + offset
        y = [float(r['optimality_gap']) for r in table]
        ax.bar(x, y, .30, color=color, label=label)
        zeros = [i for i, value in enumerate(y) if abs(value) < 1e-12]
        if zeros:
            ax.scatter(x[zeros], np.zeros(len(zeros)), s=7, color=color, zorder=4, clip_on=False)
    ax.set(xticks=np.arange(len(SIZES)), xticklabels=SIZES, xlabel='Available helpers', ylabel='Potential gap to B7')
    ax.grid(axis='y', alpha=.23)
    ax.legend(frameon=False)


def runtime_chart(ax, controls):
    for policy, color, marker, label in (('B5', COLORS[4], 'D', 'Marginal greedy'), ('B6', COLORS[5], '^', 'Potential game'),
                                         ('B7', COLORS[0], 'o', 'Exhaustive profiles')):
        ax.semilogy(SIZES, [1000 * float(r['evaluation_seconds']) for r in control_rows(controls, policy)],
                    color=color, marker=marker, ms=3.8, lw=1.1, label=label)
    ax.set(xticks=SIZES, xlabel='Available helpers', ylabel='Solver time (ms)')
    ax.grid(axis='y', alpha=.23)
    ax.legend(frameon=False)


def rows_of(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def pick_trace(output):
    raw = output / 'raw'
    traces = raw / 'traces'
    entries = read_json(raw / 'evaluation_traces.json')
    order = sorted((r for r in entries if 'B6' in r['policies'].split('|')),
                   key=lambda r: (r['setting'] != 'heterogeneous', r['seed']))
    for entry in order:
        path = traces / entry['file']
        events = rows_of(path)
        if not any(r['event'] == 'helper_dispatch' for r in events) and entry != order[-1]:
            continue
        matched = {name: rows_of(traces / row['file']) for name in ('B1', 'B5') for row in entries
                   if row['setting'] == entry['setting'] and row['seed'] == entry['seed']
                   and name in row['policies'].split('|')}
        matched['B6'] = events
        geometry = read_json(traces / f"evaluation_{entry['setting']}_{entry['seed']}_0_geometry.json")
        return entry, matched, geometry
    raise RuntimeError('A representative trajectory was not archived')


def remaining_chart(ax, representative, traces):
    setting, seed = representative['setting'], representative['seed']
    traces = list(traces.items())
    # Use remaining WU relative to the same inventory, supplied from trace geometry/ledger totals.
    total = representative['total_wu']
    for (policy, rows), style in zip(traces, ('--', ':', '-')):
        t, rest = [0.], [total]
        current = total
        for r in rows:
            if r['event'] == 'task_done':
                current -= r['weight_wu']
                t.append(r['time_s'] / 60.)
                rest.append(max(0., current))
            elif r['event'] == 'mission_deadline':
                t.append(r['time_s'] / 60.)
                rest.append(max(0., current))
        ax.step(t, rest, where='post', lw=1.13, ls=style, color=COLORS[POLICIES.index(policy)], label=policy)
    ax.set(xlabel='Mission time (min)', ylabel='Remaining workload (WU)', title=f'{SETTINGS[setting]}, seed {seed}')
    ax.legend(frameon=False)
    ax.grid(axis='y', alpha=.2)


def geo_chart(ax, representative, events, geometry):
    present = defaultdict(list)
    for row in events:
        if row['event'] == 'op_start':
            point = row['x_m'], row['y_m']
            end = row['end']
            if point != tuple(end):
                present[row['kind']].append((row['uav'], point, end))
    for grid in geometry['grids']:
        x, y, a, b = grid['bounds']
        ax.add_patch(Rectangle((x,y), a-x,b-y, facecolor='none', edgecolor='.45', lw=.65))
        ax.text(x + 55, b - 115, f"G{grid['id']}", color='.20', fontsize=7)
    for kind in ('scan', 'transition', 'observation_transit'):
        for uid, point, end in present[kind]:
            ax.plot((point[0], end[0]), (point[1], end[1]), color='#5f7383', lw=.53, alpha=.38)
    for uid, point, end in present['helper_transit']:
        ax.annotate('', xy=end, xytext=point, arrowprops={'arrowstyle': '->', 'color': '#D55E00', 'lw': 1.15})
    ax.scatter(*geometry['config']['base_m'], marker='^', s=20, color='.15', zorder=3)
    ax.set(xlabel='Easting (m)', ylabel='Northing (m)', title=f"B6, seed {representative['seed']}", aspect='equal')
    ax.legend(handles=[Line2D([], [], color='#5f7383', lw=.7, label='Survey route'),
                       Line2D([], [], color='#D55E00', lw=1.15, label='Field reallocation')],
              loc='upper left', bbox_to_anchor=(1.01, 1.), frameon=False)


def figures(output, summary, controls, convergence):
    directory = output / 'figures'
    directory.mkdir(exist_ok=True)
    export(directory, '01_potential_iterations', lambda ax: convergence_chart(ax, convergence))
    export(directory, '02_workload_completion', lambda ax: workload_chart(ax, summary), width=7.05, height=3.06)
    export(directory, '03_optimality_gap', lambda ax: gap_chart(ax, controls))
    export(directory, '04_solver_runtime', lambda ax: runtime_chart(ax, controls))
    representative, traces, geometry = pick_trace(output)
    from report_game import records
    example = next(r for r in records(output / 'raw/evaluation_missions.csv') if r['setting'] == representative['setting']
                   and int(r['seed']) == representative['seed'] and r['policy'] == 'B6')
    representative['total_wu'] = float(example['total_wu'])
    export(directory, '05_remaining_workload', lambda ax: remaining_chart(ax, representative, traces))
    export(directory, '06_geographical_reallocation', lambda ax: geo_chart(ax, representative, traces['B6'], geometry),
           height=2.9)
