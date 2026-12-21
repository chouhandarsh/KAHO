"""Exact append-only route forecasts with a cached committed prefix."""
from dataclasses import dataclass, replace

import joint_bridge
from battery import cost, safe_after
from forecast_game import Epoch, GridSchedule


@dataclass(frozen=True, slots=True)
class Cursor:
    time: float
    point: tuple
    energy: float
    previous: str | None
    entry: str | None
    stopped: str | None = None


def walk(flight, state, ops):
    time, point, energy = state.time, state.point, state.energy
    seen = {}
    stop = None
    for op in ops:
        if time + op.seconds > flight.config.deadline_s:
            stop = 'deadline'
            break
        if not safe_after(energy, op, flight.config):
            stop = 'battery'
            break
        time, point, energy = time + op.seconds, op.end, energy - cost(op, flight.config)
        if op.task:
            seen[op.task] = time
    return replace(state, time=time, point=point, energy=energy, stopped=stop), seen


def enter(flight, crew):
    cursor = Cursor(flight.now, crew.point, crew.battery_j, crew.previous, crew.entry)
    protected = crew.protected
    seen = {}
    if crew.live is not None:
        op = crew.live
        if not protected or protected[0] != op:
            raise AssertionError('Live operation differs from committed route')
        cursor = replace(cursor, time=crew.live_end_s, point=op.end, energy=crew.battery_j - cost(op, flight.config))
        if op.task:
            seen[op.task] = crew.live_end_s
        protected = protected[1:]
    cursor, observed = walk(flight, cursor, protected)
    if crew.block_cell:
        cursor = replace(cursor, previous=crew.block_cell)
    return cursor, seen | observed


def advance(flight, state, block, *, more):
    ops = flight.coverage.operations(block, state.point, state.previous, state.entry, more)
    end, observed = walk(flight, state, ops)
    return replace(end, previous=flight.tasks[block[0]].cell, entry=None), observed


def prefix(flight, crew, queue, *, can_append):
    state, observed = enter(flight, crew)
    for index, block in enumerate(queue):
        if state.stopped:
            break
        state, seen = advance(flight, state, block, more=can_append or index < len(queue) - 1)
        observed.update(seen)
    return state, observed


def append_pending(flight, crews, queues, pending):
    queues = {uid: list(queue) for uid, queue in queues.items()}
    routes = {crew.uid: prefix(flight, crew, queues[crew.uid], can_append=bool(pending)) for crew in crews}
    for block in pending:
        winner = None
        for uid, (state, _) in routes.items():
            if state.stopped:
                continue
            end, new = advance(flight, state, block, more=True)
            if all(key in new for key in block):
                priority = max(new[key] for key in block), uid
                if winner is None or priority < winner[0]:
                    winner = priority, end, new
        if winner:
            (_, uid), end, new = winner
            seen = routes[uid][1]
            seen.update(new)
            routes[uid] = end, seen
            queues[uid].append(block)
    return queues, flight.distinct(seen for _, seen in routes.values())


class ProjectedGrid(GridSchedule):
    def incumbent_score(self, mask):
        if mask not in self.masks:
            removed = {block for index, slot in enumerate(self.slots) if mask & 1 << index for block in slot.blocks}
            queues = {c.uid: tuple(b for b in c.queue if b not in removed) for c in self.incumbents}
            pending = tuple(b for b in self.pending if b not in removed)
            flight = self.epoch.flight
            _, observed = append_pending(flight, self.incumbents, queues, pending)
            self.masks[mask] = flight.score(observed)
        return self.masks[mask]


class ProjectedEpoch(Epoch):
    def __init__(self, mission, ids, weights, **limits):
        super().__init__(mission, ids, weights, **limits)
        self.grids = {j: ProjectedGrid(self, j, catalogue.incumbents, catalogue.pending, mission.remaining(j))
                      for j, catalogue in self.grids.items()}
