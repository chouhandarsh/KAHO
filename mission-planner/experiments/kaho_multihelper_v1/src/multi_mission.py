"""Discrete-event concurrent survey using Phase 0 flight and service primitives."""
from dataclasses import dataclass, field
import heapq
from itertools import count
from math import dist, fsum, isclose

import phase_bridge  # checks archives before importing Phase 0 primitives
from battery import EPS, Pack, cost, safe_after
from event_log import EventLog
from grids import Grid
from mission import PRODUCTIVE_KINDS, TRAVEL_KINDS
from routes import transit
from servicing import ServiceCenter
from uav import READY, State, Vehicle

from coverage import Coverage
from work_ledger import Ledger, Status

PREPARATION = {'outbound', 'helper_transit', 'entry_wait', 'status'}


@dataclass(slots=True)
class Assignment:
    grid: int
    role: str
    queue: list[tuple[str, ...]]
    entry: str | None
    block: tuple[str, ...] = ()
    previous: str | None = None


@dataclass(slots=True)
class GridRun:
    grid: Grid
    active: dict[int, Assignment] = field(default_factory=dict)
    retirement_seen: bool = False
    request_s: float | None = None
    shortage: bool = False


@dataclass(frozen=True, slots=True)
class Directive:
    grid: int
    first_cell: str | None = None


class MultiMission:
    def __init__(self, config, world, initial, *, helpers=True, directives=None,
                 initial_charge=None, revocations=()):
        self.config = config
        self.world = world
        self.initial = {grid: tuple(ids) for grid, ids in sorted(initial.items())}
        physical = [uid for ids in self.initial.values() for uid in ids]
        if (len(set(physical)) != len(physical) or len(physical) != config.initial_active
                or not set(physical) <= set(range(1, config.physical_fleet + 1))
                or not self.initial.keys() <= {grid.id for grid in world.grids}):
            raise ValueError('Invalid initial grid mapping')
        self.helpers = helpers
        self.directives = directives
        self.revocations = tuple(revocations)
        self.log = EventLog()
        self.now = 0.
        self.events = []
        self.sequence = count()
        self.coverage = Coverage(world, config)
        self.ledger = Ledger(world.tasks, self.record)
        self.grids = {grid.id: GridRun(grid) for grid in world.grids}
        self.dirty_grids = set(self.grids)
        self.assignments = {}
        self.vehicles = {}
        self.ends = {}
        self.canceled = set()
        self.deadline_seen = False
        self.completion_s = None if world.tasks else 0.
        charge = initial_charge or {}
        for uid in range(1, config.physical_fleet + 1):
            energy = charge.get(uid, config.capacity_j)
            if not config.safe_j <= energy <= config.capacity_j:
                raise ValueError('Initial energy is outside pack limits')
            self.vehicles[uid] = Vehicle(uid, config.base_m, Pack(uid, energy), energy)
        if not charge.keys() <= self.vehicles.keys():
            raise ValueError('Initial energy specified for unknown UAV')
        self.service = ServiceCenter(config)
        self.starting_j = fsum(u.pack.joules for u in self.vehicles.values()) + config.service.spare_packs * config.capacity_j

    def record(self, event, uav=None, grid=None, **data):
        self.log.add(self.now, event, uav, grid, **data)

    def schedule(self, when, kind, key):
        if when < self.now:
            raise ValueError('Events cannot run backwards')
        heapq.heappush(self.events, (when, next(self.sequence), kind, key))

    def change(self, uav, new, *, field=False):
        old = uav.state
        if field and old == State.SURVEYING and new == State.DEPLOYING and uav.operation is None:
            uav.state = new  # direct inter-grid flight within the same sortie
        else:
            uav.change(new)
        self.record('state', uav, previous=old.value)

    def pending(self, grid):
        return self.coverage.blocks(grid, lambda key: self.ledger.entries[key].state == Status.PENDING)

    def remaining(self, grid):
        return self.coverage.blocks(grid, lambda key: self.ledger.entries[key].state != Status.COMPLETED)

    def workload(self, keys):
        return fsum(self.world.tasks[key].weight_wu for key in keys)

    def owned(self, uid, blocks):
        return (key for block in blocks for key in block if self.ledger.entries[key].owner == uid)

    def update(self):
        inventories = {}
        for uid, assignment in self.assignments.items():
            keys = tuple(self.owned(uid, (assignment.block, *assignment.queue)))
            # Do not mask a missing reservation on a queued block.
            if set(keys) != {key for block in (assignment.block, *assignment.queue) for key in block
                             if self.ledger.entries[key].state != Status.COMPLETED}:
                raise AssertionError('A route contains unowned unfinished tasks')
            if self.grids[assignment.grid].active[uid] is not assignment or self.vehicles[uid].grid != assignment.grid:
                raise AssertionError('Physical assignment and grid membership diverged')
            inventories[uid] = assignment.grid, keys
            self.vehicles[uid].remaining_wu = self.workload(keys)
        memberships = [(uid, gid) for gid, grid in self.grids.items() for uid in grid.active]
        if sorted(memberships) != sorted((uid, grid) for uid, (grid, _) in inventories.items()):
            raise AssertionError('Duplicate or missing grid membership')
        self.ledger.validate(inventories)

    def attach(self, uid, grid, queue, role, *, field=False):
        uav = self.vehicles[uid]
        if uid in self.assignments or not queue:
            raise AssertionError('Busy UAV or empty dispatch')
        entry = 'helper_transit' if field else 'outbound'
        self.ledger.reserve(flatten(queue), uid)
        assignment = Assignment(grid, role, list(queue), entry)
        self.assignments[uid] = assignment
        self.grids[grid].active[uid] = assignment
        self.dirty_grids.add(grid)
        source = uav.grid
        uav.grid = grid
        if not field:
            uav.initial_j = uav.pack.joules
            uav.sortie += 1
        self.change(uav, State.DEPLOYING, field=field)
        cell = self.world.tasks[queue[0][0]].cell
        self.record(role, uav, source_grid=source, tasks=list(flatten(queue)),
                    travel_s=dist(uav.point, self.coverage.cells[cell].center) / self.config.travel_speed_mps)
        self.update()

    def detach(self, uid):
        assignment = self.assignments[uid]
        keys = tuple(self.owned(uid, (assignment.block, *assignment.queue)))
        self.ledger.release(keys, uid)
        del self.assignments[uid]
        del self.grids[assignment.grid].active[uid]
        self.dirty_grids.add(assignment.grid)
        self.vehicles[uid].remaining_wu = 0.
        self.update()

    def start(self, uav, op):
        if uav.operation is not None or uav.point != op.start or not safe_after(uav.pack.joules, op, self.config):
            raise AssertionError(f'Conflicting or unsafe operation for UAV {uav.id}')
        if op.task:
            self.ledger.begin(op.task, uav.id)
        uav.operation = op
        self.ends[uav.id] = self.now + op.seconds
        self.record('op_start', uav, kind=op.kind, end=list(op.end), duration_s=op.seconds,
                    power_w=self.config.power_w[op.power_mode], task=op.task)
        self.schedule(self.ends[uav.id], 'operation', uav.id)

    def depart(self, uav, reason):
        if uav.id in self.assignments:
            self.detach(uav.id)
        if reason == 'battery':
            if uav.state == State.SURVEYING:
                self.change(uav, State.HANDOFF_PENDING)
            self.grids[uav.grid].retirement_seen = True
            self.record('battery_retirement', uav, remaining_tasks=sum(map(len, self.remaining(uav.grid))),
                        other_active=sorted(self.grids[uav.grid].active))
        self.change(uav, State.RETURNING)
        self.record('return_departure', uav, reason=reason)
        self.start(uav, transit(uav.point, self.config.base_m, self.config, 'return'))

    def advance(self, uid):
        uav = self.vehicles[uid]
        plan = self.assignments[uid]
        if uav.operation is not None:
            return
        if not plan.block and plan.queue:
            plan.block = plan.queue.pop(0)
            uav.current_route = self.coverage.operations(plan.block, uav.point, plan.previous, plan.entry, bool(plan.queue))
            plan.entry = None
            uav.route_cursor = 0
        if not plan.block:
            return
        op = uav.current_route[uav.route_cursor]
        if not safe_after(uav.pack.joules, op, self.config):
            self.depart(uav, 'battery')
        elif self.now + op.seconds > self.config.deadline_s:
            self.depart(uav, 'deadline')
        else:
            self.start(uav, op)

    def finish(self, uid):
        uav = self.vehicles[uid]
        op = uav.operation
        energy = cost(op, self.config)
        uav.pack.joules -= energy
        uav.used_j += energy
        uav.point = op.end
        uav.operation = None
        del self.ends[uid]
        if uav.pack.joules < self.config.safe_j - EPS:
            raise AssertionError('Safety reserve violated')
        if op.kind in TRAVEL_KINDS or op.kind == 'helper_transit':
            uav.travel_s += op.seconds
        if op.kind in PRODUCTIVE_KINDS:
            uav.survey_s += op.seconds
        self.record('op_end', uav, kind=op.kind, used_j=energy, duration_s=op.seconds, task=op.task)
        if uav.state == State.RETURNING:
            self.record('land', uav)
            self.change(uav, State.BATTERY_SERVICE)
            uav.grid = uav.route_cursor = None
            uav.current_route = ()
            self.service.enqueue(self, uav)
            return
        if uid in self.canceled:
            self.canceled.remove(uid)
            self.record('helper_arrival_canceled', uav, target_complete=not self.remaining(uav.grid))
            self.depart(uav, 'canceled_assignment')
            return
        next_index = uav.route_cursor + 1
        if uav.state == State.DEPLOYING and uav.current_route[next_index].kind not in PREPARATION:
            self.change(uav, State.SURVEYING)
            self.record('helper_arrival' if op.kind == 'helper_transit' else 'survey_ready', uav)
            self.dirty_grids.add(uav.grid)
        plan = self.assignments[uid]
        if op.task:
            task = self.world.tasks[op.task]
            self.ledger.finish(op.task, uid, self.now, uav.sortie)
            if task.kind == 'coverage':
                uav.done_cells.add(task.cell)
            self.record('task_done', uav, task=op.task, task_kind=task.kind, weight_wu=task.weight_wu)
            if not self.remaining(plan.grid):
                self.record('grid_complete', uav)
            if len(self.ledger.completed) == len(self.world.tasks):
                self.completion_s = self.now
                self.record('mission_work_complete')
        uav.route_cursor = next_index
        if uav.route_cursor == len(uav.current_route):
            plan.previous = self.world.tasks[plan.block[0]].cell
            plan.block = ()
        if op.task:
            self.update()

    def forecast(self, uid, queue, *, inbound=None):
        """Project a fixed queue through every leg, including the live operation's remainder."""
        uav = self.vehicles[uid]
        config = self.config
        point, when, energy = uav.point, self.now, uav.pack.joules
        observed = {}
        plan = self.assignments.get(uid) if inbound is None else None
        previous = plan.previous if plan else None
        entry = plan.entry if plan else inbound

        def follow(ops):
            nonlocal point, when, energy
            for op in ops:
                if when + op.seconds > config.deadline_s or not safe_after(energy, op, config):
                    return False
                when += op.seconds
                energy -= cost(op, config)
                point = op.end
                if op.task:
                    observed[op.task] = when
            return True

        if plan and plan.block:
            route = uav.current_route[uav.route_cursor:]
            if uav.operation is not None:
                op = uav.operation
                when = self.ends[uid]
                energy -= cost(op, config)
                point = op.end
                if op.task:
                    observed[op.task] = when
                route = route[1:]
            if not follow(route):
                return observed
            previous = self.world.tasks[plan.block[0]].cell
        for index, block in enumerate(queue):
            if not follow(self.coverage.operations(block, point, previous, entry, index + 1 < len(queue))):
                break
            previous = self.world.tasks[block[0]].cell
            entry = None
        return observed

    def grid_forecast(self, queues, pending):
        """Append feasible pending cells to incumbents, charging every connector."""
        queues = {uid: list(queue) for uid, queue in queues.items()}
        projections = {uid: self.forecast(uid, queue) for uid, queue in queues.items()}
        for block in pending:
            winner = None
            for uid, queue in queues.items():
                updated = self.forecast(uid, (*queue, block))
                if all(key in updated for key in block):
                    key = max(updated[task] for task in block), uid
                    if winner is None or key < winner[0]:
                        winner = key, updated
            if winner:
                (_, uid), updated = winner
                queues[uid].append(block)
                projections[uid] = updated
        return queues, {key: when for result in projections.values() for key, when in result.items()}

    def fill_pending(self, grid):
        runtime = self.grids[grid]
        pool = self.pending(grid)
        if not pool or not runtime.active:
            return
        queues, observed = self.grid_forecast({uid: a.queue for uid, a in runtime.active.items()}, pool)
        for uid, queue in queues.items():
            old = runtime.active[uid].queue
            extra = queue[len(old):]
            if extra:
                self.ledger.reserve(flatten(extra), uid)
                old.extend(extra)
                self.record('work_reassigned', self.vehicles[uid], tasks=list(flatten(extra)))
                self.update()
        if not self.pending(grid) and runtime.retirement_seen and runtime.request_s is None:
            self.record('residual_covered', grid=grid, projected_tasks=len(observed))

    def recover_deficit(self, grid):
        runtime = self.grids[grid]
        pending = self.pending(grid)
        if not pending:
            runtime.request_s = None
            runtime.shortage = False
            return
        if not runtime.retirement_seen or self.now >= self.config.deadline_s:
            return
        if runtime.request_s is None:
            runtime.request_s = self.now
            self.record('replacement_request', grid=grid, residual_tasks=sum(map(len, pending)),
                        residual_wu=self.workload(flatten(pending)))
        ready = sorted((uav for uav in self.vehicles.values() if uav.state in READY),
                       key=lambda uav: (uav.available_s, uav.id))
        for uav in ready:
            pending = self.pending(grid)
            if not pending:
                break
            for series in self.coverage.contiguous(pending):
                projection = self.forecast(uav.id, series, inbound='outbound')
                prefix = []
                for block in series:
                    if not all(key in projection for key in block):
                        break
                    prefix.append(block)
                if prefix:
                    self.attach(uav.id, grid, prefix, 'replacement_dispatch')
                    break
        if self.pending(grid) and not runtime.shortage:
            self.record('reserve_shortage', grid=grid, residual_tasks=sum(map(len, self.pending(grid))),
                        ready_aircraft=len(ready))
            runtime.shortage = True

    def revoke(self, uid):
        uav = self.vehicles[uid]
        plan = self.assignments.get(uid)
        if (plan is None or plan.role != 'helper_dispatch' or uav.operation is None
                or uav.operation.kind != 'helper_transit'):
            self.record('revocation_ignored', uav, reason='no_unstarted_inbound_reservation')
            return
        self.detach(uid)
        self.canceled.add(uid)
        self.record('helper_reservation_revoked', uav, arrival_s=self.ends[uid], reason='priority_update')

    def handle(self, event, key):
        if event == 'operation':
            self.finish(key)
        elif event == 'deadline':
            self.deadline_seen = True
        elif event == 'revoke':
            self.revoke(key)
        elif event == 'swap_done':
            self.service.finish_swap(self, self.vehicles[key])
        elif event == 'charge_done':
            self.service.finish_charge(self, key)
        elif event == 'ready':
            uav = self.vehicles[key]
            uav.available_s = self.now
            self.change(uav, State.READY_FOR_REDEPLOYMENT)
            self.record('ready', uav)
            self.dirty_grids.update(grid for grid, run in self.grids.items() if run.retirement_seen)
        else:
            raise ValueError(f'Unknown event: {event}')

    def run(self):
        from helper_policy import assign_helper

        for uav in self.vehicles.values():
            self.record('state', uav, previous=None)
        self.record('resources', charged_spares=len(self.service.full), chargers=self.config.service.chargers,
                    swap_bays=self.config.service.swap_bays)
        self.schedule(self.config.deadline_s, 'deadline', None)
        for when, uid in self.revocations:
            self.schedule(when, 'revoke', uid)
        for grid, ids in self.initial.items():
            blocks = self.pending(grid)
            for index, uid in enumerate(ids):
                start = index * len(blocks) // len(ids)
                end = (index + 1) * len(blocks) // len(ids)
                subset = blocks[start:end]
                if not subset or self.config.deadline_s <= 0:
                    continue
                if self.forecast(uid, subset[:1], inbound='outbound'):
                    self.attach(uid, grid, subset, 'initial_dispatch')
                else:
                    self.record('initial_dispatch_blocked', self.vehicles[uid], grid=grid,
                                reason='energy_or_deadline')
        for uid in tuple(self.assignments):
            self.advance(uid)
        deadline_logged = False
        while self.events:
            self.now = self.events[0][0]
            while self.events and self.events[0][0] == self.now:
                _, _, event, key = heapq.heappop(self.events)
                self.handle(event, key)
            for uid in sorted(self.assignments):
                self.advance(uid)
            if self.events and self.events[0][0] == self.now:
                continue  # finish simultaneous zero-duration captures before decisions
            self.service.pump(self)
            for grid in sorted(self.dirty_grids):
                self.fill_pending(grid)
            for uid, plan in sorted(self.assignments.items()):
                uav = self.vehicles[uid]
                if plan.queue or plan.block or uav.operation is not None:
                    continue
                complete = not self.remaining(plan.grid)
                self.detach(uid)
                if not (complete and self.helpers and self.now < self.config.deadline_s
                        and assign_helper(self, uav)):
                    self.depart(uav, 'assignment_complete')
            changed = [self.grids[grid] for grid in self.dirty_grids]
            self.dirty_grids.clear()
            for grid in sorted(changed, key=lambda g: (self.now if g.request_s is None else g.request_s, g.grid.id)):
                self.recover_deficit(grid.grid.id)
            for uid in sorted(self.assignments):
                self.advance(uid)
            if self.deadline_seen and not deadline_logged and not (self.events and self.events[0][0] == self.now):
                self.record('mission_deadline', unfinished=len(self.world.tasks) - len(self.ledger.completed))
                deadline_logged = True
        self.validate()
        return self

    def validate(self):
        self.update()
        assert not self.assignments and not self.canceled
        packs = (*(uav.pack for uav in self.vehicles.values()), *self.service.all_uninstalled())
        assert len({pack.id for pack in packs}) == len(packs) == self.config.physical_fleet + self.config.service.spare_packs
        assert all(self.config.safe_j - EPS <= pack.joules <= self.config.capacity_j + EPS for pack in packs)
        charged = fsum(row['added_j'] for row in self.log.rows if row['event'] == 'charge_done')
        used = fsum(u.used_j for u in self.vehicles.values())
        assert isclose(fsum(pack.joules for pack in packs), self.starting_j + charged - used, abs_tol=1e-7)
        assert all(u.operation is None and u.point == self.config.base_m for u in self.vehicles.values())
        assert all(time <= self.config.deadline_s for time, _, _ in self.ledger.completed.values())


def flatten(blocks):
    return (key for block in blocks for key in block)
