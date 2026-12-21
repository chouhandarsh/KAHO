"""Validated input configuration with SI-unit field names."""
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ServiceConfig:
    mode: str
    swap_bays: int
    chargers: int
    spare_packs: int
    swap_s: float
    charge_s: float
    turnaround_s: float


@dataclass(frozen=True)
class BuildingsConfig:
    layout: str
    density_per_km2: float
    mixed_multipliers: tuple
    cluster_sigma_m: float
    clusters: int
    uniform_fraction: float
    followup_probability: float


@dataclass(frozen=True)
class Config:
    area_m: tuple
    grid_shape: tuple
    base_m: tuple
    camera_footprint_m: tuple
    cross_overlap: float
    along_overlap: float
    survey_speed_mps: float
    travel_speed_mps: float
    turn_90_s: float
    observation_dwell_s: float
    status_report_s: float
    airborne_wait_s: float
    deadline_s: float
    endurance_s: float
    safety_fraction: float
    power_w: dict
    initial_active: int
    physical_fleet: int
    service: ServiceConfig
    buildings: BuildingsConfig
    master_seed: int

    @property
    def capacity_j(self):
        return self.power_w["survey"] * self.endurance_s

    @property
    def safe_j(self):
        return self.capacity_j * self.safety_fraction


def configuration(data):
    d = deepcopy(data)
    d.pop("pilots", None)
    for key in ("area_m", "grid_shape", "base_m", "camera_footprint_m"):
        d[key] = tuple(d[key])
        if len(d[key]) != 2:
            raise ValueError(f"{key} must have two coordinates")
    d["service"] = ServiceConfig(**d["service"])
    d["buildings"]["mixed_multipliers"] = tuple(d["buildings"]["mixed_multipliers"])
    d["buildings"] = BuildingsConfig(**d["buildings"])
    c = Config(**d)
    b, s = c.buildings, c.service
    positive = (*c.area_m, *c.camera_footprint_m, *c.grid_shape, c.survey_speed_mps, c.travel_speed_mps,
                c.endurance_s, c.power_w["survey"], s.swap_s, s.charge_s, b.cluster_sigma_m, b.clusters)
    nonnegative = (c.deadline_s, c.turn_90_s, c.observation_dwell_s, c.status_report_s, c.airborne_wait_s,
                   s.turnaround_s, b.density_per_km2, *b.mixed_multipliers, *c.power_w.values())
    counts = (c.initial_active, c.physical_fleet, *c.grid_shape, b.clusters, s.chargers,
              s.spare_packs, s.swap_bays, c.master_seed)
    if (any(not isfinite(x) or x <= 0 for x in positive)
            or any(not isfinite(x) or x < 0 for x in nonnegative)
            or any(type(n) is not int or n < 0 for n in counts)
            or c.initial_active > min(c.physical_fleet, c.grid_shape[0]*c.grid_shape[1])
            or not 0 <= c.safety_fraction < 1
            or any(not 0 <= x < 1 for x in (c.cross_overlap, c.along_overlap))
            or any(not 0 <= x <= 1 for x in (b.followup_probability, b.uniform_fraction))
            or not all(0 <= x <= m for x,m in zip(c.base_m,c.area_m))
            or b.layout not in {"uniform","mixed","clustered"} or not b.mixed_multipliers
            or s.mode not in {"charge","swap"}
            or set(c.power_w) != {"survey","travel","hover","turn","communication","waiting"}):
        raise ValueError("Invalid mission parameters")
    return c


def load(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def override(data, changes):
    result = deepcopy(data)
    for key, value in changes.items():
        if key in {"service","buildings","power_w"}:
            result[key].update(value)
        else:
            result[key] = value
    return result
