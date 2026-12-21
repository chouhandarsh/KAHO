"""Immediate field/reserve decisions on the archived event-driven simulator."""
import joint_bridge
from game_mission import GameMission
from forecast_game import FrozenFlight
from multi_mission import flatten

from recruitment import ready_airframes
from route_projection import append_pending


class JointMission(GameMission):
    def __init__(self, config, world, initial, select, **options):
        super().__init__(config, world, initial, select, **options)
        if self.period_s:
            raise ValueError('Phase 2C uses immediate decision epochs')
        self.review = set()
        self.proactive_away = set()

    def record(self, event, uav=None, grid=None, **details):
        if event == 'battery_retirement':
            self.review.add('retirement')
            details['proactive_sortie'] = uav.id in self.proactive_away
        elif event == 'ready':
            self.review.add('servicing_complete')
            self.proactive_away.discard(uav.id)
        elif event == 'reserve_shortage':
            details['ready_uids'] = list(ready_airframes(self))
            details['proactive_away_uids'] = sorted(self.proactive_away)
        elif event in ('survey_ready', 'helper_arrival'):
            self.review.add('survey_arrival')
        super().record(event, uav, grid, **details)

    def grid_forecast(self, queues, pending):
        flight = FrozenFlight(self)
        crews = tuple(flight.crew(self, uid) for uid in queues)
        return append_pending(flight, crews, queues, pending)

    def commit_joint(self, result, field, reserves):
        ready = set(ready_airframes(self))
        if set(reserves) - ready:
            raise AssertionError('Reserve changed before commitment')
        owners = {}
        reserved = set()
        selected = set()
        for uid, _, slot in result.decisions:
            if uid not in field and uid not in reserves or uid in selected or uid in self.assignments:
                raise AssertionError('A chosen aircraft is not uncommitted and eligible')
            keys = set(flatten(slot.blocks))
            if reserved & keys:
                raise AssertionError('Joint plan duplicates assigned work')
            reserved.update(keys)
            selected.add(uid)
            if slot.owner is not None:
                owners.setdefault(slot.owner, set()).update(slot.blocks)
        for uid, blocks in owners.items():
            if not blocks <= set(self.assignments[uid].queue):
                raise AssertionError('A selected task block changed before commitment')
        for uid, blocks in owners.items():
            assignment = self.assignments[uid]
            assignment.queue[:] = [b for b in assignment.queue if b not in blocks]
            self.ledger.release(flatten(sorted(blocks)), uid)
        if owners:
            self.update()
        for uid, grid, slot in result.decisions:
            airborne = uid in field
            self.attach(uid, grid, slot.blocks, 'helper_dispatch' if airborne else 'proactive_reserve_dispatch',
                        field=airborne)
            if not airborne:
                self.proactive_away.add(uid)
        for uid in field:
            if uid not in selected:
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
        self.schedule(0., 'opening_review', None)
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
                self.review.add('field_completion')
            if self.review:
                field = tuple(sorted(self.available_field))
                triggers = tuple(sorted(self.review))
                self.available_field.clear()
                self.review.clear()
                if self.now < self.config.deadline_s and len(self.ledger.completed) < len(self.world.tasks):
                    result, reserves = self.select(self, field, triggers)
                    self.commit_joint(result, field, reserves)
                else:
                    for uid in field:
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
        return self

    def handle(self, event, key):
        if event == 'opening_review':
            self.review.add('mission_opening')
        else:
            super().handle(event, key)
