"""Deterministic controls and seeded integrations for Phase 2A."""
from dataclasses import dataclass, replace

from phase_bridge import PHASE0
from cells import Task
from config import configuration, load, override
from controls import cases as phase0_cases
from geography import Building, make_world

from multi_mission import Directive, MultiMission


BASE = load(PHASE0 / 'configs/default.yaml')


@dataclass(frozen=True)
class Scenario:
    config: object
    world: object
    initial: dict
    options: dict

    def run(self, **changes):
        return MultiMission(self.config, self.world, self.initial, **(self.options | changes)).run()


def fixture(width, height, grid_count, initial, *, energy=100_000, fleet=None, deadline=700.,
            base=None, dwell=20., followups=(), turns=0., **options):
    physical = sum(map(len, initial.values()))
    # The original configuration validator ties active aircraft to grid count.
    # Validate all physical settings there, then allow independent occupancy here.
    c = configuration(override(BASE, dict(
        area_m=[width, height], grid_shape=[grid_count, 1], base_m=base or [width / 2, 0],
        camera_footprint_m=[100, 100], cross_overlap=0., along_overlap=0., turn_90_s=turns,
        observation_dwell_s=dwell, deadline_s=deadline, endurance_s=energy / 100,
        initial_active=min(physical, grid_count), physical_fleet=fleet if fleet is not None else physical,
        power_w={key: 100. for key in BASE['power_w']},
        buildings={'density_per_km2': 0}, service={'mode': 'charge', 'chargers': 1, 'charge_s': 30,
                                                   'turnaround_s': 0, 'spare_packs': 0},
    )))
    c = replace(c, initial_active=physical)
    world = make_world(c, 0)
    groups = {}
    tasks = dict(world.tasks)
    buildings = []
    cells = {cell.id: cell for cell in world.cells}
    for index, spec in enumerate(followups, 1):
        cell = cells[spec[0]]
        point = (cell.center[0] + spec[1], cell.center[1] + spec[2])
        task = Task(f'B{index}', cell.grid, cell.id, 'followup', point, c.observation_dwell_s)
        groups.setdefault(cell.id, []).append(task)
        tasks[task.id] = task
        buildings.append(Building(index, point, True))
    world = replace(world, tasks=tasks, buildings=tuple(buildings),
                    followups={cell: tuple(group) for cell, group in groups.items()})
    return Scenario(c, world, initial, options)


def marked(grid, count):
    return tuple((f'G{grid}:0:{row}', 10., 0.) for row in range(count))


def controls():
    a = phase0_cases(BASE)['A']
    return {
        'A': Scenario(a, make_world(a, 0), {1: (1,)}, {}),
        'B': fixture(100, 600, 1, {1: (1, 2)}),
        'C': fixture(200, 800, 2, {1: (1,), 2: (2,)}, followups=marked(2, 7),
                     directives={1: Directive(2)}),
        'D': fixture(300, 1200, 3, {1: (1,), 2: (2,), 3: (3,)}, followups=marked(2, 11),
                     directives={1: Directive(2), 3: Directive(2)}),
        'E': fixture(100, 900, 1, {1: (1, 2, 3)}, energy=50_000, fleet=4, dwell=65.,
                     initial_charge={1: 19_000.}, followups=(('G1:0:0', 0., 0.),)),
        'F': fixture(200, 800, 2, {1: (1,), 2: (2,)}, followups=marked(2, 7),
                     initial_charge={1: 42_300.}, directives={1: Directive(2)}),
        'G': fixture(500, 400, 5, {1: (1,), 2: (4,), 3: (5,), 4: (3,), 5: (2,)}, base=[250, 50],
                     dwell=15., followups=tuple((f'G5:0:{row}', 0., 0.) for row in range(3)) + (('G4:0:0', 0., 0.),),
                     revocations=((82., 1),), directives={1: Directive(5, 'G5:0:3'), 3: Directive(5, 'G5:0:3')}),
        'H': fixture(500, 800, 5, {1: (1,), 2: (4,), 3: (5,), 4: (3,), 5: (2, 6)}, base=[250, 50],
                     dwell=80., followups=tuple((f'G5:0:{row}', 0., 0.) for row in (0, 1, 4, 5)),
                     initial_charge={2: 43_000.}, directives={1: Directive(5, 'G5:0:7')}),
        'I': fixture(300, 1200, 3, {1: (1,), 2: (2,), 3: (3,)}, followups=marked(2, 11),
                     directives={1: Directive(2, 'G2:0:8'), 3: Directive(2, 'G2:0:8')}),
        'J': fixture(500, 400, 5, {1: (1,), 2: (4,), 3: (5,), 4: (3,), 5: (2,)}, base=[250, 50],
                     dwell=10., followups=tuple((f'G5:0:{row}', 0., 0.) for row in range(3)),
                     directives={1: Directive(5, 'G5:0:3')}),
    }


def seeded(seed):
    c = configuration(override(BASE, {'buildings': {'layout': 'mixed'}}))
    world = make_world(c, seed)
    return Scenario(c, world, {grid.id: (grid.id,) for grid in world.grids}, {})
