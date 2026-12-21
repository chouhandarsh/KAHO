"""Frozen flight inputs and deterministic, withdrawal-closed joint task schedules."""
from dataclasses import dataclass
from functools import cached_property
from math import ceil, dist, fsum, isfinite

import game_bridge
from battery import cost, safe_after
from multi_mission import flatten
from uav import State


@dataclass(frozen=True, slots=True)
class Weights:
    alpha: float = .5
    beta: float = .5
    gamma: float = 0.

    def __post_init__(self):
        values = self.alpha, self.beta, self.gamma
        if any(not isfinite(x) or x < 0 for x in values) or abs(fsum(values) - 1.) > 1e-12:
            raise ValueError('Utility weights must be nonnegative and sum to one')

    def potential(self, delta_q, delta_area, knowledge_wu, horizon, reference):
        return (self.alpha * delta_q / reference + self.beta * delta_area / (horizon * reference)
                + self.gamma * knowledge_wu / reference)


@dataclass(frozen=True, slots=True)
class KnowledgeTerm:
    """Eqs. 56–58 accept externally supplied scores. Phase 2B uses own mode."""
    distinct_wu: float
    mode_score: float
    own_score: float

    @property
    def weighted_gain(self):
        return self.distinct_wu * (self.mode_score - self.own_score)


@dataclass(frozen=True, slots=True)
class Crew:
    uid: int
    point: tuple
    battery_j: float
    queue: tuple = ()
    previous: str | None = None
    entry: str | None = None
    protected: tuple = ()
    live: object = None
    live_end_s: float | None = None
    block_cell: str | None = None
    surveying: bool = False


@dataclass(frozen=True, slots=True)
class Slot:
    owner: int | None
    blocks: tuple
    point: tuple


@dataclass(frozen=True, slots=True)
class Score:
    q: float = 0.
    area: float = 0.

    def __add__(self, other):
        return Score(self.q + other.q, self.area + other.area)


@dataclass(frozen=True, slots=True)
class Match:
    score: Score
    slots: tuple


@dataclass(frozen=True, slots=True)
class Profile:
    phi: float
    delta_q: float
    delta_area: float
    decisions: tuple
    residual: tuple


class FrozenFlight:
    def __init__(self, mission):
        self.now = mission.now
        self.config = mission.config
        self.coverage = mission.coverage
        self.tasks = mission.world.tasks

    def crew(self, mission, uid):
        uav = mission.vehicles[uid]
        plan = mission.assignments.get(uid)
        if plan is None:
            return Crew(uid, uav.point, uav.pack.joules)
        protected = uav.current_route[uav.route_cursor:] if plan.block else ()
        cell = self.tasks[plan.block[0]].cell if plan.block else None
        return Crew(uid, uav.point, uav.pack.joules, tuple(plan.queue), plan.previous, plan.entry,
                    protected, uav.operation, mission.ends.get(uid), cell, uav.state == State.SURVEYING)

    def forecast(self, crew, queue, *, inbound=None):
        time, point, energy = self.now, crew.point, crew.battery_j
        previous, entry = crew.previous, inbound or crew.entry
        observed = {}

        def follow(ops):
            nonlocal time, point, energy
            for op in ops:
                if time + op.seconds > self.config.deadline_s or not safe_after(energy, op, self.config):
                    return False
                time += op.seconds
                point = op.end
                energy -= cost(op, self.config)
                if op.task:
                    observed[op.task] = time
            return True

        protected = crew.protected
        if crew.live is not None:
            if not protected or protected[0] != crew.live:
                raise AssertionError('Live operation is outside the frozen route')
            op = crew.live
            time, point = crew.live_end_s, op.end
            energy -= cost(op, self.config)
            if op.task:
                observed[op.task] = time
            protected = protected[1:]
        if not follow(protected):
            return observed
        if crew.block_cell:
            previous = crew.block_cell
        for index, block in enumerate(queue):
            route = self.coverage.operations(block, point, previous, entry, index + 1 < len(queue))
            if not follow(route):
                break
            previous, entry = self.tasks[block[0]].cell, None
        return observed

    def distinct(self, schedules):
        combined = {}
        for schedule in schedules:
            if combined.keys() & schedule.keys():
                raise AssertionError('Forecast credited the same survey task twice')
            combined.update(schedule)
        return combined

    def score(self, observed):
        deadline = self.config.deadline_s
        if not all(self.now <= time <= deadline for time in observed.values()):
            raise AssertionError('Observation outside frozen horizon')
        return Score(fsum(self.tasks[key].weight_wu for key in observed),
                     fsum(self.tasks[key].weight_wu * (deadline - time) for key, time in observed.items()))


def partition(flight, crew, pending, slot_blocks, max_slots):
    """Split contiguous unstarted runs into disjoint, immutable transfer slots."""
    runs = [(None, series, False) for series in flight.coverage.contiguous(pending)]
    for c in crew:
        if c.surveying and c.queue:
            runs.append((c.uid, tuple(flight.coverage.contiguous(c.queue))[-1], True))
    if not runs:
        return ()
    # For scarcity, largest runs get the catalog budget first. A suffix split
    # keeps more alternative arrival points close to the end of the route.
    size = max(slot_blocks, ceil(sum(len(run) for _, run, _ in runs) / max_slots))
    out = []
    for owner, run, tail in sorted(runs, key=lambda r: (-len(r[1]), r[0] or 0, r[1])):
        if tail:
            first = len(run) % size or size
            chunks = (run[:first], *(run[k:k + size] for k in range(first, len(run), size)))
        else:
            chunks = (run[k:k + size] for k in range(0, len(run), size))
        for chunk in chunks:
            cell = flight.tasks[chunk[0][0]].cell
            out.append(Slot(owner, chunk, flight.coverage.cells[cell].center))
            if len(out) == max_slots:
                return tuple(out)
    return tuple(out)


class GridSchedule:
    def __init__(self, epoch, grid, incumbents, pending, remaining):
        self.epoch, self.grid = epoch, grid
        self.incumbents, self.pending = incumbents, pending
        self.work = fsum(epoch.flight.tasks[k].weight_wu for k in flatten(remaining))
        self.slots = partition(epoch.flight, incumbents, pending, epoch.slot_blocks, epoch.max_slots)
        self.edges = {}
        self.masks = {}
        self.matches = {}

    def edge(self, uid, ix):
        key = uid, ix
        if key not in self.edges:
            blocks = self.slots[ix].blocks
            observed = self.epoch.flight.forecast(self.epoch.players[uid], blocks, inbound='helper_transit')
            self.edges[key] = self.epoch.flight.score(observed) if observed.keys() == set(flatten(blocks)) else None
        return self.edges[key]

    def incumbent_score(self, mask):
        if mask not in self.masks:
            removed = {block for ix, slot in enumerate(self.slots) if mask & 1 << ix for block in slot.blocks}
            queues = {c.uid: [b for b in c.queue if b not in removed] for c in self.incumbents}
            flight = self.epoch.flight
            projects = {c.uid: flight.forecast(c, queues[c.uid]) for c in self.incumbents}
            for block in self.pending:
                if block in removed:
                    continue
                winner = None
                for c in self.incumbents:
                    revised = flight.forecast(c, (*queues[c.uid], block))
                    if all(key in revised for key in block):
                        proposal = max(revised[k] for k in block), c.uid
                        if winner is None or proposal < winner[0]:
                            winner = proposal, revised
                if winner:
                    (_, uid), revised = winner
                    queues[uid].append(block)
                    projects[uid] = revised
            self.masks[mask] = flight.score(flight.distinct(projects.values()))
        return self.masks[mask]

    def match(self, ids):
        if ids in self.matches:
            return self.matches[ids]
        states = {0: Match(Score(), ())}
        for uid in ids:
            updated = {}
            edges = [(ix, score) for ix in range(len(self.slots)) if (score := self.edge(uid, ix)) is not None]
            for mask, selected in states.items():
                for ix, score in edges:
                    bit = 1 << ix
                    if mask & bit:
                        continue
                    candidate = Match(selected.score + score, (*selected.slots, ix))
                    next_mask = mask | bit
                    kept = updated.get(next_mask)
                    if kept is None or self.rank(candidate) > self.rank(kept):
                        updated[next_mask] = candidate
            states = updated
        ranked = [Match(plan.score + self.incumbent_score(mask), plan.slots) for mask, plan in states.items()]
        chosen = max(ranked, key=self.rank, default=None)
        self.matches[ids] = chosen
        return chosen

    def rank(self, match):
        e = self.epoch
        return e.weights.potential(match.score.q, match.score.area, 0., e.horizon, e.reference), tuple(-i for i in match.slots)


class Epoch:
    def __init__(self, mission, player_ids, weights=Weights(), *, slot_blocks=2, max_slots=10):
        self.flight = FrozenFlight(mission)
        self.horizon = mission.config.deadline_s - mission.now
        if self.horizon <= 0 or slot_blocks <= 0 or max_slots <= 0:
            raise ValueError('Positive horizon and partition limits required')
        self.reference = mission.ledger.total or 1.
        self.weights = weights
        self.slot_blocks, self.max_slots = slot_blocks, max_slots
        self.ids = tuple(sorted(player_ids))
        if len(set(self.ids)) != len(self.ids) or any(uid in mission.assignments for uid in self.ids):
            raise ValueError('Epoch players must be distinct and uncommitted')
        self.players = {uid: self.flight.crew(mission, uid) for uid in self.ids}
        self.zero = (0,) * len(self.ids)
        self.grids = {}
        for grid, run in sorted(mission.grids.items()):
            remaining = mission.remaining(grid)
            if remaining:
                crew = tuple(self.flight.crew(mission, uid) for uid in sorted(run.active))
                self.grids[grid] = GridSchedule(self, grid, crew, mission.pending(grid), remaining)
        self.profiles = {}

    @cached_property
    def actions(self):
        return tuple((0, *(j for j, grid in self.grids.items()
                           if any(grid.edge(uid, ix) is not None for ix in range(len(grid.slots))))) for uid in self.ids)

    def evaluate(self, profile):
        if profile not in self.profiles:
            if len(profile) != len(self.ids) or any(j != 0 and j not in self.grids for j in profile):
                raise ValueError('Unknown joint action')
            self.profiles[profile] = self.schedule(profile)
        return self.profiles[profile]

    def schedule(self, profile):
        gains, areas, choices, residual = [], [], [], []
        for j, grid in self.grids.items():
            ids = tuple(uid for uid, target in zip(self.ids, profile) if target == j)
            plan = grid.match(ids)
            if plan is None:
                return None
            base = grid.incumbent_score(0)
            if plan.score.q > grid.work + 1e-7:
                raise AssertionError('Grid forecast exceeds distinct outstanding workload')
            gains.append(plan.score.q - base.q)
            areas.append(plan.score.area - base.area)
            residual.append((j, max(0., grid.work - plan.score.q)))
            choices.extend((uid, j, grid.slots[ix]) for uid, ix in zip(ids, plan.slots))
        delta_q, delta_area = fsum(gains), fsum(areas)
        # Own model implies K_mode = K_own for every scheduled helper.
        phi = self.weights.potential(delta_q, delta_area, 0., self.horizon, self.reference)
        return Profile(phi, delta_q, delta_area, tuple(sorted(choices)), tuple(residual))

    def travel(self, result, uid):
        slot = next(slot for helper, _, slot in result.decisions if helper == uid)
        return dist(self.players[uid].point, slot.point)
