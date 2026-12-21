"""A battery pack can occupy exactly one vehicle or service location."""
from dataclasses import dataclass
from math import dist

EPS = 1e-8


@dataclass(slots=True)
class Pack:
    id: int
    joules: float


def cost(operation, config):
    return config.power_w[operation.power_mode]*operation.seconds


def return_cost(point, config):
    return dist(point,config.base_m)/config.travel_speed_mps*config.power_w["travel"]


def safe_after(joules, operation, config):
    return joules-cost(operation,config) >= config.safe_j+return_cost(operation.end,config)-EPS
