"""Print-sized figures generated from the measured control event logs."""
from collections import defaultdict
from itertools import cycle

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle


COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#332288')
DASHES = ('solid', 'dashed', 'dashdot', 'dotted')


def aircraft(uid):
    return COLORS[(uid - 1) % len(COLORS)]


def figure(out, name, draw, *, width=3.48, height=2.6):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8,
                         'axes.titlesize': 9, 'legend.fontsize': 7, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(width, height), layout='constrained')
    draw(ax)
    fig.savefig(out / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(out / f'{name}.png', dpi=600)
    plt.close(fig)


def map_view(ax, mission, legs, limit, *, after=False):
    for grid in mission.world.grids:
        x0, y0, x1, y1 = grid.bounds
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor='.35', linewidth=.6))
        ax.text((x0 + x1) / 2, y1 + 25, f'Grid {grid.id}', ha='center', va='bottom', fontsize=7)
    for building in mission.world.buildings:
        ax.scatter(*building.point, color='.4', marker='+', s=9, zorder=1)
    for uid, route in legs.items():
        for leg in route:
            if not after and leg.start_s >= limit or leg.start == leg.end:
                continue
            end = leg.end if after or leg.end_s <= limit else leg.at(limit)
            styles = {'helper_transit': '--', 'outbound': ':', 'return': ':'}
            if leg.kind == 'return':
                continue
            alpha = .85 if not after or leg.end_s > limit else .23
            ax.plot([leg.start[0], end[0]], [leg.start[1], end[1]], styles.get(leg.kind, '-'),
                    color=aircraft(uid), lw=1.1, alpha=alpha)
    for key, (time, uid, _) in mission.ledger.completed.items():
        task = mission.world.tasks[key]
        if task.kind != 'coverage' or not after and time >= limit:
            continue
        ax.scatter(*task.point, s=8, color=aircraft(uid), alpha=.9 if not after or time > limit else .3, zorder=3)
    ax.scatter(*mission.config.base_m, marker='^', color='.15', s=15, zorder=4)
    ax.set(xlabel='Easting (m)', ylabel='Northing (m)', xlim=(-32, mission.config.area_m[0] + 32),
           ylim=(-25, mission.config.area_m[1] + 80))
    ax.legend(handles=[*[Line2D([], [], color=aircraft(uid), label=f'UAV {uid}') for uid in legs],
                       Line2D([], [], color='.15', linestyle='--', label='Helper travel')],
              ncols=2, loc='upper left', bbox_to_anchor=(1., 1.), frameon=False)


def assignments(ax, mission, when):
    snapshot = {}
    for row in mission.log.rows:
        if row['time_s'] > when:
            break
        if row['event'] == 'task_state':
            snapshot[row['task']] = row['status'], row['owner']
    cells = [cell for cell in mission.world.cells if cell.grid == 2]
    for item in cells:
        state, owner = snapshot[item.id]
        x0, y0, x1, y1 = item.bounds
        color = '.83' if state == 'COMPLETED' else '.95' if state == 'PENDING' else aircraft(owner)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=color, alpha=.65, edgecolor='.25', lw=.7))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, str(item.row + 1), ha='center', va='center', fontsize=6)
    x0, y0, x1, y1 = mission.grids[2].grid.bounds
    ax.set(xlim=(x0 - 9, x1 + 9), ylim=(y0, y1), xlabel='Easting (m)', ylabel='Northing (m)')
    ax.legend(handles=[Patch(facecolor='.83', label='Completed'),
                       *[Patch(facecolor=aircraft(uid), alpha=.65, label=f'UAV {uid} reservation') for uid in (2, 1, 3)]],
              frameon=False, loc='upper left', bbox_to_anchor=(1., 1.))


def workload(ax, missions):
    for (label, mission), style in zip(missions, cycle(DASHES)):
        times, work = [0.], [mission.ledger.total]
        accumulated = 0.
        for row in mission.log.rows:
            if row['event'] == 'task_done':
                accumulated += row['weight_wu']
                times.append(row['time_s'])
                work.append(max(0., mission.ledger.total - accumulated))
        ax.step(times, work, where='post', label=label, ls=style, lw=1.35)
    ax.set(xlabel='Mission time (s)', ylabel='Remaining workload (WU)')
    ax.grid(axis='y', alpha=.2)
    ax.legend(frameon=False)


def timeline(ax, mission, legs, *, event):
    palette = {'Survey': '#0072B2', 'Deploy/return': '#999999', 'Help transit': '#D55E00', 'Charging': '#009E73'}
    for uid, route in legs.items():
        for leg in route:
            kind = ('Help transit' if leg.kind == 'helper_transit' else
                    'Deploy/return' if leg.kind in ('return', 'outbound') else 'Survey')
            ax.barh(uid, leg.end_s - leg.start_s, left=leg.start_s, height=.56, color=palette[kind], lw=0)
    active_charge = defaultdict(list)
    for row in mission.log.rows:
        if row['event'] == 'charge_start' and row['uav']:
            active_charge[row['uav']].append(row['time_s'])
        elif row['event'] == 'charge_done' and row['uav']:
            uid = row['uav']
            start = active_charge[uid].pop(0)
            ax.barh(uid, row['time_s'] - start, left=start, height=.56, color=palette['Charging'], lw=0)
        elif row['event'] == event:
            ax.axvline(row['time_s'], ls='--', lw=.85, color='.2')
    ax.set(xlabel='Mission time (s)', ylabel='Physical UAV', yticks=sorted(legs))
    ax.legend(handles=[*[Patch(facecolor=color, label=label) for label, color in palette.items()],
                       Line2D([], [], ls='--', lw=.85, color='.2',
                              label='Retirement' if event == 'battery_retirement' else 'Helper dispatch')],
              frameon=False, ncols=2, loc='upper center', bbox_to_anchor=(.5, 1.28))


def render(out, missions, legs):
    d = missions['D']
    dispatch = next(row['time_s'] for row in d.log.rows if row['event'] == 'helper_dispatch')
    figure(out, '01_before_assistance', lambda ax: map_view(ax, d, legs['D'], dispatch), height=3.4)
    figure(out, '02_after_assistance', lambda ax: map_view(ax, d, legs['D'], dispatch, after=True), height=3.4)
    figure(out, '03_distinct_assignments', lambda ax: assignments(ax, d, dispatch), height=3.5)
    figure(out, '04_remaining_workload', lambda ax: workload(ax, [('Helpers enabled', d),
                                                               ('Helpers disabled', missions['D_no_help'])]))
    figure(out, '05_uav_activity', lambda ax: timeline(ax, d, legs['D'], event='helper_dispatch'))
    figure(out, '06_concurrent_retirement', lambda ax: timeline(ax, missions['E'], legs['E'], event='battery_retirement'))
