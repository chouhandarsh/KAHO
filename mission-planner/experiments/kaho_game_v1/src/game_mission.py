"""Batch field decisions on the archived Phase 2A execution engine."""
import math

import game_bridge
from battery import cost, safe_after, return_cost
from multi_mission import MultiMission, flatten
from routes import hold
from uav import State
from work_ledger import Status


class GameMission(MultiMission):
    def __init__(self, config, world, initial, select, *, period_s=0., **options):
        super().__init__(config, world, initial, **options)
        if not math.isfinite(period_s) or period_s < 0:
            raise ValueError('Decision period must be zero or positive')
        self.select = select
        self.period_s = period_s
        self.waiting = set()
        self.available_field = set()
        self.credit = None

    def update(self):
        if self.credit is None:
            super().update()
        else:
            uid, task = self.credit
            if self.ledger.entries[task].state != Status.COMPLETED or self.ledger.completed[task][1] != uid:
                raise AssertionError('Confirmed task and physical owner differ')
            uav = self.vehicles[uid]
            uav.remaining_wu = max(0., uav.remaining_wu - self.world.tasks[task].weight_wu)

    def finish(self, uid):
        uav = self.vehicles[uid]
        op = uav.operation
        if uid in self.waiting:
            if op.kind != 'coordination_hold' or not safe_after(uav.pack.joules, op, self.config):
                raise AssertionError('Unsafe or mismatched coordination hold')
            energy = cost(op, self.config)
            uav.pack.joules -= energy
            uav.used_j += energy
            uav.operation = None
            del self.ends[uid]
            self.waiting.remove(uid)
            self.available_field.add(uid)
            self.record('op_end', uav, kind=op.kind, used_j=energy, duration_s=op.seconds, task=None)
        else:
            self.credit = (uid, op.task) if op.task else None
            try:
                super().finish(uid)
            finally:
                self.credit = None

    def release_finished_assignments(self):
        for uid, plan in sorted(self.assignments.items()):
            uav = self.vehicles[uid]
            if plan.queue or plan.block or uav.operation is not None:
                continue
            self.detach(uid)
            has_work = len(self.ledger.completed) < len(self.world.tasks)
            have_energy = uav.pack.joules > self.config.safe_j + return_cost(uav.point, self.config)
            if not has_work or self.now >= self.config.deadline_s or not have_energy:
                self.depart(uav, 'assignment_complete')
                continue
            if self.period_s:
                target = math.ceil(self.now / self.period_s) * self.period_s
                duration = target - self.now
                if duration > 1e-8:
                    op = hold('coordination_hold', uav.point, duration, 'waiting')
                    if target >= self.config.deadline_s or not safe_after(uav.pack.joules, op, self.config):
                        self.record('coordination_hold_rejected', uav, duration_s=duration)
                        self.depart(uav, 'field_wait_unavailable')
                        continue
                    self.waiting.add(uid)
                    self.start(uav, op)
                    continue
            self.available_field.add(uid)

    def commit(self, result, ids):
        by_owner = {}
        reserved = set()
        for uid, _, slot in result.decisions:
            if uid not in ids:
                raise AssertionError('Scheduled UAV was not in the decision batch')
            keys = set(flatten(slot.blocks))
            if keys & reserved:
                raise AssertionError('Joint profile tried to reserve a task twice')
            reserved.update(keys)
            if slot.owner is not None:
                by_owner.setdefault(slot.owner, set()).update(slot.blocks)
        for owner, blocks in by_owner.items():
            plan = self.assignments[owner]
            if not blocks <= set(plan.queue):
                raise AssertionError('An observation is no longer in the unstarted queue')
        for owner, blocks in by_owner.items():
            plan = self.assignments[owner]
            plan.queue[:] = [block for block in plan.queue if block not in blocks]
            self.ledger.release(flatten(sorted(blocks)), owner)
        self.update()
        for uid, grid, slot in result.decisions:
            self.attach(uid, grid, slot.blocks, 'helper_dispatch', field=True)
        helped = {uid for uid, _, _ in result.decisions}
        for uid in ids:
            if uid not in helped:
                self.depart(self.vehicles[uid], 'assignment_complete')

    def run(self):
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
                subset = blocks[index * len(blocks) // len(ids):(index + 1) * len(blocks) // len(ids)]
                if not subset or self.config.deadline_s <= 0:
                    continue
                if self.forecast(uid, subset[:1], inbound='outbound'):
                    self.attach(uid, grid, subset, 'initial_dispatch')
                else:
                    self.record('initial_dispatch_blocked', self.vehicles[uid], grid=grid, reason='energy_or_deadline')
        for uid in tuple(self.assignments):
            self.advance(uid)
        deadline_logged = False
        while self.events:
            self.now = self.events[0][0]
            self.drain()
            if self.events and self.events[0][0] == self.now:
                continue
            self.service.pump(self)
            for grid in sorted(self.dirty_grids):
                self.fill_pending(grid)
            self.release_finished_assignments()
            if self.available_field:
                ids = tuple(sorted(self.available_field))
                self.available_field.clear()
                if self.now < self.config.deadline_s and len(self.ledger.completed) < len(self.world.tasks):
                    result = self.select(self, ids)
                    self.record('field_opportunity', players=list(ids))
                    self.commit(result, ids)
                else:
                    for uid in ids:
                        self.depart(self.vehicles[uid], 'assignment_complete')
            affected = sorted((self.grids[grid] for grid in self.dirty_grids),
                              key=lambda g: (self.now if g.request_s is None else g.request_s, g.grid.id))
            self.dirty_grids.clear()
            for grid in affected:
                self.recover_deficit(grid.grid.id)
            for uid in sorted(self.assignments):
                self.advance(uid)
            if self.deadline_seen and not deadline_logged and not (self.events and self.events[0][0] == self.now):
                self.record('mission_deadline', unfinished=len(self.world.tasks) - len(self.ledger.completed))
                deadline_logged = True
        self.validate()
        if self.waiting or self.available_field:
            raise AssertionError('Unresolved field availability')
        return self

    def drain(self):
        import heapq

        while self.events and self.events[0][0] == self.now:
            _, _, event, key = heapq.heappop(self.events)
            self.handle(event, key)
        for uid in sorted(self.assignments):
            self.advance(uid)
