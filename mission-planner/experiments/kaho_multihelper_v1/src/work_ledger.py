"""Exclusive observation ownership and conservation by persistent task ID."""
from dataclasses import dataclass
from enum import Enum
from math import fsum


class Status(str, Enum):
    PENDING = 'PENDING'
    RESERVED = 'RESERVED'
    IN_PROGRESS = 'IN_PROGRESS'
    COMPLETED = 'COMPLETED'


@dataclass(slots=True)
class Entry:
    state: Status = Status.PENDING
    owner: int | None = None


class Ledger:
    def __init__(self, tasks, emit):
        self.tasks = tasks
        self.emit = emit
        self.entries = {key: Entry() for key in tasks}
        self.completed = {}
        self.total = fsum(task.weight_wu for task in tasks.values())

    def move(self, keys, old, new, owner):
        keys = tuple(keys)
        if len(set(keys)) != len(keys):
            raise ValueError('Duplicate task in transaction')
        prior_owner = None if old == Status.PENDING else owner
        if not all(self.entries[key] == Entry(old, prior_owner) for key in keys):
            raise ValueError(f'Illegal reservation or ownership transition for UAV {owner}: {keys}')
        for key in keys:
            self.entries[key] = Entry(new, owner if new in (Status.RESERVED, Status.IN_PROGRESS) else None)
            self.emit('task_state', grid=self.tasks[key].grid, task=key,
                      owner=owner, previous=old.value, status=new.value)

    def reserve(self, keys, owner):
        self.move(keys, Status.PENDING, Status.RESERVED, owner)

    def release(self, keys, owner):
        self.move(keys, Status.RESERVED, Status.PENDING, owner)

    def begin(self, key, owner):
        self.move((key,), Status.RESERVED, Status.IN_PROGRESS, owner)

    def finish(self, key, owner, when, sortie):
        self.move((key,), Status.IN_PROGRESS, Status.COMPLETED, owner)
        self.completed[key] = (when, owner, sortie)

    def validate(self, assignments):
        assigned = {}
        for owner, (grid, keys) in assignments.items():
            for key in keys:
                if key in assigned or self.tasks[key].grid != grid:
                    raise AssertionError(f'Conflicting or wrong-grid assignment: {key}')
                assigned[key] = owner
        observed = {key: e.owner for key, e in self.entries.items() if e.owner is not None}
        if assigned != observed:
            raise AssertionError('Reservation and route inventories differ')
        if {key for key, e in self.entries.items() if e.state == Status.COMPLETED} != self.completed.keys():
            raise AssertionError('Observation credits and ledger differ')
        complete = fsum(self.tasks[key].weight_wu for key in self.completed)
        unfinished = fsum(t.weight_wu for key, t in self.tasks.items() if key not in self.completed)
        if abs(complete + unfinished - self.total) > 1e-7:
            raise AssertionError('Workload was lost or created')
