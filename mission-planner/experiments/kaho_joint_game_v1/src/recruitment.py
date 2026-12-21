"""Field-first recruitment over one frozen Phase 2B slot catalogue."""
from dataclasses import dataclass
from functools import cached_property
from math import fsum
from time import perf_counter

import joint_bridge
from battery import EPS
from forecast_game import Weights
from multi_mission import flatten
from solver import solve
from uav import READY
from route_projection import ProjectedEpoch, prefix


@dataclass(frozen=True, slots=True)
class ReservePolicy:
    standby_floor: int = 1
    max_slots: int = 10
    slot_blocks: int = 2


class View:
    """Use the same cached frozen schedules with selected inactive players at zero."""

    def __init__(self, epoch, field, reserve=()):
        self.epoch = epoch
        self.ids = (*field, *reserve)
        self.grids = epoch.grids
        self.zero = (0,) * len(self.ids)

    @cached_property
    def actions(self):
        return tuple((0, *(j for j, grid in self.grids.items()
                           if any(grid.edge(uid, k) is not None for k in range(len(grid.slots))))) for uid in self.ids)

    def evaluate(self, profile):
        if len(profile) != len(self.ids):
            raise ValueError('Profile length does not match active view')
        choices = dict(zip(self.ids, profile))
        return self.epoch.evaluate(tuple(choices.get(uid, 0) for uid in self.epoch.ids))

    def travel(self, result, uid):
        return self.epoch.travel(result, uid)


def ready_airframes(mission):
    return tuple(uav.id for uav in sorted(mission.vehicles.values(), key=lambda u: (u.available_s, u.id))
                 if uav.state in READY and uav.operation is None and uav.id not in mission.assignments
                 and uav.grid is None and uav.available_s <= mission.now and uav.point == mission.config.base_m
                 and uav.pack.joules >= mission.config.safe_j)


def project_retirement(flight, crew):
    """First energy-limited stop on the frozen committed route, if it occurs in time."""
    end, _ = prefix(flight, crew, crew.queue, can_append=False)
    return end.time if end.stopped == 'battery' else None


def protect_ready(mission, epoch, ready, residual, floor):
    """Keep an available first replacement for each supportable current request."""
    pending = {}
    for grid, runtime in mission.grids.items():
        if runtime.retirement_seen and residual.get(grid, 0.) > EPS:
            if blocks := mission.pending(grid):
                pending[grid] = blocks
    urgent = {}
    for grid in sorted(pending, key=lambda j: (mission.grids[j].request_s if mission.grids[j].request_s is not None
                                               else mission.now, j)):
        for uid in ready:
            if uid in urgent:
                continue
            aircraft = epoch.players[uid]
            if any(set(series[0]) <= epoch.flight.forecast(aircraft, series[:1], inbound='outbound').keys()
                   for series in mission.coverage.contiguous(pending[grid])):
                urgent[uid] = grid
                break
    # The current-request guard remains active even in the floor-zero sensitivity.
    projected = (any(project_retirement(epoch.flight, crew) is not None
                     for grid in epoch.grids.values() for crew in grid.incumbents)
                 if floor and any(uid not in urgent for uid in ready) else False)
    standby = tuple(uid for uid in ready if uid not in urgent)[:floor if projected else 0]
    return urgent, standby


@dataclass(slots=True)
class Plan:
    view: View
    field: tuple
    pending_reserve: tuple
    admitted: tuple
    urgent: dict
    standby: tuple
    trial: object
    trial_schedule: object
    seconds: float

    @property
    def eligible_field(self):
        return tuple(uid for uid, choices in zip(self.view.ids, self.view.actions)
                     if uid in self.field and len(choices) > 1)


def recruit(mission, field, rules=ReservePolicy()):
    start = perf_counter()
    field = tuple(sorted(field))
    ready = ready_airframes(mission)
    if set(field) & set(ready):
        raise AssertionError('Field and base roles cannot overlap')
    epoch = ProjectedEpoch(mission, (*field, *ready), Weights(), slot_blocks=rules.slot_blocks, max_slots=rules.max_slots)
    field_view = View(epoch, field)
    trial = solve(field_view, 'B6')
    overview = field_view.evaluate(trial.profile)
    residual = dict(overview.residual)
    allowed = {grid for grid, wu in residual.items() if wu > EPS}
    urgent, standby = {}, ()
    admitted = []
    if allowed and ready:
        urgent, standby = protect_ready(mission, epoch, ready, dict(field_view.evaluate(field_view.zero).residual),
                                        rules.standby_floor)
        for uid in ready:
            if uid in urgent or uid in standby:
                continue
            reached = False
            crew = epoch.players[uid]
            for grid, catalogue in epoch.grids.items():
                for index, slot in enumerate(catalogue.slots):
                    score = None
                    if grid in allowed:
                        forecast = epoch.flight.forecast(crew, slot.blocks, inbound='outbound')
                        if forecast.keys() == set(flatten(slot.blocks)):
                            score = epoch.flight.score(forecast)
                    catalogue.edges[uid, index] = score
                    reached |= score is not None
            if reached:
                admitted.append(uid)
    # Canonical physical order within role. Keeping field players first preserves
    # the same starting sweep and action order for the two primary algorithms.
    view = View(epoch, field, tuple(sorted(admitted)))
    return Plan(view, field, ready, tuple(sorted(admitted)), urgent, standby, trial, overview, perf_counter() - start)


def forecast_covered(schedule, view):
    return fsum(view.grids[j].work - remaining for j, remaining in schedule.residual)
