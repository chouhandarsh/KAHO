"""Predeclared synthetic settings and controlled frozen decision instances."""
from dataclasses import replace
from random import Random

from game_bridge import ROOT
from config import configuration, load, override
from geography import make_world
from scenarios import BASE, fixture

from forecast_game import Epoch, Weights
from game_mission import GameMission


CONFIG = ROOT / 'configs/protocol.yaml'
DESIGN = load(CONFIG)
WEIGHTS = Weights(**DESIGN['weights'])


def settings(split):
    start = DESIGN[f'{split}_seed_base']
    for index, (name, entry) in enumerate(DESIGN['settings'].items()):
        beginning = start + DESIGN['per_setting_stride'] * index
        total = DESIGN['development_seeds_per_setting'] if split == 'development' else entry['seeds']
        for seed in range(beginning, beginning + total):
            yield name, seed


def world_for(setting, seed):
    config = configuration(override(BASE, DESIGN['settings'][setting]['changes']))
    world = make_world(config, seed)
    initial = {grid.id: (index,) for index, grid in enumerate(world.grids[:config.initial_active], 1)}
    return config, world, initial


def frozen(mission, players, **changes):
    return Epoch(mission, players, WEIGHTS,
                 **({'slot_blocks': DESIGN['slot_blocks'], 'max_slots': DESIGN['max_slots']} | changes))


def decision_control(name, count, tuning=0):
    rng = Random(tuning + count * 19)
    height = 600
    width = 400
    deadline = 160.
    endowments = {}
    positions = [(float((80 + 105 * (index % 3)) % width), float(320 + rng.randint(-40, 100)))
                 for index in range(count)]
    if name == 'unreachable':
        endowments[count + 2] = .20 * 36_000 + 610.
        positions[-1] = (200., 60.)
    elif name == 'no_benefit':
        deadline = 37.
    followup_cells = [('G1:0:1', 5., 0.), ('G1:0:3', -8., 0.), ('G1:1:2', 0., 5.),
                      ('G2:0:1', -5., 0.), ('G2:1:4', 8., 0.)]
    if name == 'imbalance':
        followup_cells.extend((f'G1:1:{row}', 4., 0.) for row in (0, 3, 4, 5))
    s = fixture(width, height, 2, {1: (1,), 2: (2,)}, energy=36_000., fleet=count + 2,
                dwell=12., base=[200, 0], followups=followup_cells, turns=2.)
    m = GameMission(replace(s.config, deadline_s=deadline), s.world, s.initial, lambda *_: None)
    for grid, ids in m.initial.items():
        m.attach(ids[0], grid, m.pending(grid), 'initial_dispatch')
        m.advance(ids[0])
    # Advance both real incumbent routes to a fixed clock point. Helpers are
    # independently initialized at review positions for this decision-only test.
    t = 32.
    while m.events and m.events[0][0] <= t:
        m.now = m.events[0][0]
        m.drain()
    m.now = t
    ids = tuple(range(3, count + 3))
    for uid, point in zip(ids, positions, strict=True):
        uav = m.vehicles[uid]
        uav.point = point
        uav.pack.joules = endowments.get(uid, 21_500. + rng.randint(0, 11_000))
    return frozen(m, ids)
