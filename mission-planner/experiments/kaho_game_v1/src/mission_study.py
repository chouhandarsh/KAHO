"""Matched mission comparisons with optional exact sharing of identical trajectories."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from math import dist, fsum
from pathlib import Path
from time import perf_counter

from design import DESIGN, frozen, world_for
from evidence import reconcile
from game_mission import GameMission
from solver import POLICIES, solve


def summarize(mission, audit, names):
    rows = mission.log.rows
    events = Counter(r['event'] for r in rows)
    duration = mission.completion_s if mission.completion_s is not None else mission.config.deadline_s
    productive_s = fsum(u.survey_s for u in mission.vehicles.values())
    completed_wu = mission.workload(mission.ledger.completed)
    assert all(audit[key] for key in ('zero_duplicate_credit', 'zero_lost_tasks', 'zero_late_observations', 'energy_guard_passed'))
    flights = [r for r in rows if r['event'] == 'op_start']
    length = lambda rs: fsum(dist((r['x_m'], r['y_m']), r['end']) for r in rs)
    digest = sha256()
    for row in rows:
        digest.update((json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8'))
    return dict(completed=mission.completion_s is not None, completion_s=mission.completion_s,
                capped_duration_s=duration, total_wu=mission.ledger.total, completed_wu=completed_wu,
                unfinished_wu=max(0., mission.ledger.total - completed_wu),
                completed_pct=100. * completed_wu / mission.ledger.total if mission.ledger.total else 100.,
                productive_uav_s=productive_s, productive_utilization_pct=100. * productive_s / (duration * len(mission.vehicles))
                if duration and mission.vehicles else 0., energy_j=audit['energy_j'], flight_distance_m=length(flights),
                field_travel_m=length(r for r in flights if r['kind'] == 'helper_transit'),
                coordination_wait_s=fsum(r['duration_s'] for r in flights if r['kind'] == 'coordination_hold'),
                reserve_launches=events['replacement_dispatch'], helper_launches=events['helper_dispatch'],
                successful_reallocations=events['helper_arrival'], retirements=events['battery_retirement'],
                field_epochs=events['field_opportunity'], multi_epochs=sum(len(r['players']) > 1
                             for r in rows if r['event'] == 'field_opportunity'), observed_tasks=audit['observations'],
                min_horizontal_m=audit['minimum_horizontal_m'], proximity_intervals=audit['separation_intervals'],
                away_base_intervals=audit['away_from_base_intervals'], events=audit['checked_events'],
                trajectory_policies='|'.join(sorted(names)), event_trace_sha256=digest.hexdigest())


def matched(job):
    split, setting, seed, period, trace_dir = job
    config, world, initial = world_for(setting, seed)
    remaining = list(POLICIES if not period else ('B5', 'B6'))
    results, epoch_rows, trace_rows, convergence_rows = [], [], [], []
    while remaining:
        lead = 'B6' if 'B6' in remaining else remaining[0]
        shared = set(remaining)
        evidence = {name: [] for name in remaining}
        cursor = 0

        def select(mission, ids):
            nonlocal cursor
            cursor += 1
            start = perf_counter()
            epoch = frozen(mission, ids)
            snapshot_seconds = perf_counter() - start
            decisions = {}
            for policy in sorted(shared, key=lambda tag: (tag != lead, tag)):
                answer = solve(epoch, policy, seed=seed * 10007 + cursor)
                decisions[policy] = answer
                if answer.profile != decisions[lead].profile:
                    shared.remove(policy)
                    continue
            greedy = decisions.get('B5')
            if lead == 'B6' and greedy is None:
                greedy = solve(epoch, 'B5', seed=seed * 10007 + cursor)
            for policy in sorted(shared):
                answer = decisions[policy]
                plan = epoch.evaluate(answer.profile)
                reference = greedy if policy == 'B6' else None
                evidence[policy].append((mission.now, ids, answer, plan, snapshot_seconds, reference))
            return epoch.evaluate(decisions[lead].profile)

        keep_trace = bool(trace_dir)
        mission = GameMission(config, world, initial, select, period_s=period).run()
        audit, conflicts, _ = reconcile(mission, separation_m=DESIGN['separation_screen_m'])
        common = summarize(mission, audit, shared)
        context = dict(split=split, setting=setting, seed=seed, period_s=period)
        prefix = f'{split}_{setting}_{seed}_{period:g}_{lead}'
        if keep_trace:
            path = Path(trace_dir) / f'{prefix}.jsonl.gz'
            mission.log.write(path)
            trace_rows.append(dict(**context, policies=common['trajectory_policies'], file=path.name,
                                   conflicts=conflicts))
        for policy in sorted(shared):
            row_context = dict(**context, policy=policy)
            answer_rows = []
            for index, (time, ids, answer, plan, snapshot_seconds, greedy) in enumerate(evidence[policy], 1):
                answer_rows.append(dict(**row_context, epoch=index, time_s=time, helpers=len(ids),
                                        players='|'.join(map(str, ids)), profile='|'.join(map(str, answer.profile)),
                                        initial_phi=0., final_phi=answer.phi, delta_q=plan.delta_q,
                                        delta_area_wu_s=plan.delta_area, residual_wu=fsum(w for _, w in plan.residual),
                                        residual_by_grid=json.dumps(plan.residual), sweeps=answer.sweeps,
                                        improvements=len(answer.moves), deviation_checks=answer.deviation_checks,
                                        max_residual=answer.maximum_residual, max_profitable=answer.maximum_profitable,
                                        equilibrium=answer.equilibrium, evaluation_seconds=answer.seconds,
                                        snapshot_seconds=snapshot_seconds,
                                        b5_phi_same_snapshot=greedy.phi if greedy else None,
                                        b5_profile_same_snapshot='|'.join(map(str, greedy.profile)) if greedy else None))
                if policy == 'B6':
                    for step, move in enumerate(answer.moves, 1):
                        convergence_rows.append(dict(**row_context, epoch=index, helpers=len(ids), step=step,
                                                     **(asdict(move) | {'profile': '|'.join(map(str, move.profile))})))
            epoch_rows.extend(answer_rows)
            results.append(dict(**row_context, **common, epoch_solver_seconds=fsum(r['evaluation_seconds'] for r in answer_rows)))
        remaining = [name for name in remaining if name not in shared]
    # Keep raw geometry once per saved mission to plot the reused trace.
    if trace_dir:
        payload = dict(config=asdict(config), initial=initial, grids=[asdict(g) for g in world.grids],
                       buildings=[asdict(b) for b in world.buildings], cells=[asdict(c) for c in world.cells])
        path = Path(trace_dir) / f'{split}_{setting}_{seed}_{period:g}_geometry.json'
        path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf8')
    return results, epoch_rows, trace_rows, convergence_rows
