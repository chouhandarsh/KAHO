"""Matched study settings and frozen field/base decision controls."""
from dataclasses import asdict, replace
from random import Random

from joint_bridge import ROOT
from config import configuration, load, override
from geography import make_world
from scenarios import BASE, fixture
from uav import State
from forecast_game import Weights

from joint_mission import JointMission
from recruitment import ReservePolicy, recruit

CONFIG = ROOT / 'configs/protocol.yaml'
PROTOCOL = load(CONFIG)
RULES = ReservePolicy(PROTOCOL['standby_floor'], PROTOCOL['max_slots'], PROTOCOL['slot_blocks'])
assert PROTOCOL['weights'] == asdict(Weights())


def seeds(split):
    for index, (setting, params) in enumerate(PROTOCOL['settings'].items()):
        evaluation = split != 'development'
        if split == 'floor' and setting != PROTOCOL['floor_sensitivity_setting']:
            continue
        offset = PROTOCOL['evaluation_seed_base' if evaluation else 'development_seed_base'] + index * PROTOCOL['stride']
        count = params['seeds'] if evaluation else PROTOCOL['development_per_setting']
        if split == 'floor':
            count = PROTOCOL['floor_sensitivity_seeds']
        for seed in range(offset, offset + count):
            yield setting, seed


def inputs(setting, seed):
    config = configuration(override(BASE, PROTOCOL['settings'][setting]['changes']))
    world = make_world(config, seed)
    initial = {grid.id: (i,) for i, grid in enumerate(world.grids[:config.initial_active], 1)}
    return config, world, initial


def control(field_n, reserve_n, mode='normal'):
    rng = Random(233 + 7 * field_n + reserve_n)
    deadline = 175. if mode == 'normal' else 900. if mode == 'covered' else 49.
    followups = tuple((f'G{j}:0:{k}', 6., 0.) for j in (1, 2) for k in (0, 1, 3, 4))
    cfg = fixture(400, 600, 2, {1: (1,), 2: (2,)}, energy=38_000, fleet=2 + field_n + reserve_n,
                  deadline=deadline, dwell=14., turns=2., base=[200, 0], followups=followups)
    config = cfg.config
    if mode == 'covered':
        config = replace(config, endurance_s=1250.)
    m = JointMission(config, cfg.world, cfg.initial, lambda *_: None)
    for j, ids in m.initial.items():
        m.attach(ids[0], j, m.pending(j), 'initial_dispatch')
        m.advance(ids[0])
    now = 33.
    while m.events and m.events[0][0] <= now:
        m.now = m.events[0][0]
        m.drain()
    m.now = now
    field = tuple(range(3, 3 + field_n))
    for uid in field:
        uav = m.vehicles[uid]
        uav.state = State.SURVEYING
        uav.sortie = 1
        uav.point = (float(rng.randint(25, 370)), float(rng.randint(290, 490)))
        uav.pack.joules = .82 * config.capacity_j
    return m, field


def joint_control(field_n, reserve_n, mode='normal'):
    m, field = control(field_n, reserve_n, mode)
    return recruit(m, field, RULES)
