"""Deterministic nearest-feasible field help using contiguous cell blocks."""
from dataclasses import dataclass
from math import dist

from battery import EPS
from multi_mission import flatten
from uav import State


@dataclass(frozen=True, slots=True)
class Candidate:
    grid: int
    donor: int | None
    blocks: tuple
    travel_m: float
    predicted_wu: float
    predicted_last_s: float
    baseline_wu: float
    baseline_last_s: float


def proposals(mission, grid, pending, first_cell):
    """Only unstarted blocks move. Prefer whole suffixes and contiguous runs."""
    runtime = mission.grids[grid]
    pools = [(None, series) for series in mission.coverage.contiguous(pending)]
    for uid, assignment in sorted(runtime.active.items()):
        if assignment.queue and mission.vehicles[uid].state == State.SURVEYING:
            tail = tuple(mission.coverage.contiguous(assignment.queue))[-1]
            pools.append((uid, tail))
    for uid, series in pools:
        if uid is None:
            blocks = (series[:count] for count in range(1, len(series) + 1))
        else:
            blocks = (series[index:] for index in range(len(series)))
        for part in blocks:
            cell = mission.world.tasks[part[0][0]].cell
            if first_cell is None or cell == first_cell:
                yield uid, part, cell


def grid_candidates(mission, uav, grid, first_cell):
    pending = mission.pending(grid)
    queues = {uid: tuple(assignment.queue) for uid, assignment in mission.grids[grid].active.items()}
    _, baseline = mission.grid_forecast(queues, pending)
    base_wu = mission.workload(baseline)
    base_last = max(baseline.values(), default=mission.now)
    candidates = []
    feasible_plans = 0
    considered = 0
    for donor, blocks, cell in proposals(mission, grid, pending, first_cell):
        considered += 1
        helper = mission.forecast(uav.id, blocks, inbound='helper_transit')
        keys = set(flatten(blocks))
        if helper.keys() != keys:
            continue
        feasible_plans += 1
        revised = dict(queues)
        if donor is not None:
            revised[donor] = revised[donor][:-len(blocks)]
        _, incumbent = mission.grid_forecast(revised, tuple(block for block in pending if block not in blocks))
        if keys & incumbent.keys():
            raise AssertionError('Forecast credited overlapping work')
        observed = incumbent | helper
        combined_wu = mission.workload(observed)
        combined_last = max(observed.values())
        if (combined_wu > base_wu + EPS or
                (abs(combined_wu - base_wu) <= EPS and combined_last < base_last - EPS)):
            candidates.append(Candidate(grid, donor, blocks, dist(uav.point, mission.coverage.cells[cell].center),
                                        combined_wu, combined_last, base_wu, base_last))
    return candidates, considered, feasible_plans


def assign_helper(mission, uav):
    directive = mission.directives.get(uav.id) if mission.directives is not None else None
    if mission.directives is not None and directive is None:
        return False
    if directive and directive.first_cell:
        task = mission.ledger.entries[directive.first_cell]
        holder = mission.assignments.get(task.owner)
        if holder and holder.role == 'helper_dispatch' and mission.vehicles[task.owner].state == State.DEPLOYING:
            mission.record('helper_conflict', uav, task=directive.first_cell, current_owner=task.owner)
            mission.record('helper_rejected', uav, target_grid=directive.grid, requested_cell=directive.first_cell,
                           considered=0, feasible_plans=0, reason='inbound_reservation')
            return False
    candidates = []
    considered = feasible = 0
    for grid in mission.grids:
        if not mission.remaining(grid) or (directive and directive.grid != grid):
            continue
        first_cell = directive.first_cell if directive else None
        options, count, viable = grid_candidates(mission, uav, grid, first_cell)
        considered += count
        feasible += viable
        if options:
            candidates.append(min(options, key=lambda c: (-c.predicted_wu, c.predicted_last_s, c.travel_m,
                                                          c.donor or 0, c.blocks)))
    if not candidates:
        reason = ('travel_overhead' if feasible else 'energy_or_deadline' if considered else 'no_unstarted_block')
        mission.record('helper_rejected', uav, target_grid=directive.grid if directive else None,
                       requested_cell=directive.first_cell if directive else None, considered=considered,
                       feasible_plans=feasible, reason=reason)
        if directive and directive.first_cell and not considered:
            task = mission.ledger.entries.get(directive.first_cell)
            if task and task.owner is not None:
                mission.record('helper_conflict', uav, task=directive.first_cell, current_owner=task.owner)
        return False
    chosen = min(candidates, key=lambda c: (c.travel_m, c.grid, c.donor or 0, c.blocks))
    if chosen.donor is not None:
        old = mission.assignments[chosen.donor].queue
        del old[-len(chosen.blocks):]
        mission.ledger.release(flatten(chosen.blocks), chosen.donor)
    mission.record('helper_allocation', uav, target_grid=chosen.grid, incumbent=chosen.donor,
                   predicted_wu=chosen.predicted_wu, predicted_last_s=chosen.predicted_last_s,
                   baseline_wu=chosen.baseline_wu, baseline_last_s=chosen.baseline_last_s,
                   travel_m=chosen.travel_m, tasks=list(flatten(chosen.blocks)))
    mission.attach(uav.id, chosen.grid, chosen.blocks, 'helper_dispatch', field=True)
    return True
