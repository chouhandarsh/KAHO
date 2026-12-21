"""Synthetic buildings, task inventories and disjoint rectangular geography."""
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np
import yaml

from equations import g1

Point = tuple[float, float]
CATEGORIES = ("low", "medium", "high", "mixed", "clustered")


@dataclass(frozen=True, slots=True)
class Config:
    region_m: tuple
    grid_side_m: float
    base_m: tuple
    survey_speed_mps: float
    travel_speed_mps: float
    strip_spacing_m: float
    scan_axis: str
    survey_power_w: float
    travel_power_w: float
    battery_endurance_s: float
    safety_fraction: float
    deadline_s: float
    setup_s: float
    turn_90_s: float
    followup_s: float
    followup_probability: float
    upload_s: float
    upload_power_w: float
    building_density_per_km2: dict
    cluster_count: int
    cluster_sigma_m: float
    cluster_uniform_fraction: float
    master_seed: int
    random_seeds: int
    exhaustive_strip_limit: int

    @property
    def initial_j(self):
        return self.battery_endurance_s * self.survey_power_w

    @property
    def safety_j(self):
        return self.safety_fraction * self.initial_j

    @property
    def upload_j(self):
        return self.upload_s * self.upload_power_w


def load_config(path: Path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("region_m", "base_m"):
        data[key] = tuple(data[key])
    c = Config(**data)
    positive = (*c.region_m, c.grid_side_m, c.survey_speed_mps, c.travel_speed_mps,
                c.strip_spacing_m, c.survey_power_w, c.travel_power_w, c.battery_endurance_s,
                c.cluster_sigma_m, c.cluster_count, c.exhaustive_strip_limit)
    nonnegative = (c.deadline_s, c.setup_s, c.turn_90_s, c.followup_s, c.upload_s,
                   c.upload_power_w, c.master_seed, c.random_seeds)
    fractions = (c.safety_fraction, c.followup_probability, c.cluster_uniform_fraction)
    if (len(c.region_m) != 2 or len(c.base_m) != 2 or c.scan_axis not in {"x", "y"}
            or any(not np.isfinite(x) or x <= 0 for x in positive)
            or any(not np.isfinite(x) or x < 0 for x in nonnegative)
            or any(not 0 <= x <= 1 for x in fractions)
            or any(not 0 <= x <= limit for x, limit in zip(c.base_m, c.region_m))):
        raise ValueError("Invalid mission configuration")
    if set(c.building_density_per_km2) != set(CATEGORIES) or not c.building_density_per_km2["mixed"]:
        raise ValueError("Missing density configuration")
    rates = [v for k, v in c.building_density_per_km2.items() if k != "mixed"]
    rates += c.building_density_per_km2["mixed"]
    if any(not np.isfinite(x) or x < 0 for x in rates):
        raise ValueError("Invalid building density")
    return c


@dataclass(frozen=True, slots=True)
class Grid:
    id: int
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def area(self):
        return (self.xmax - self.xmin) * (self.ymax - self.ymin)

    @property
    def center(self):
        return ((self.xmin+self.xmax)/2, (self.ymin+self.ymax)/2)


@dataclass(frozen=True, slots=True)
class Building:
    id: int
    point: Point
    followup: bool


@dataclass(frozen=True, slots=True)
class Lane:
    id: int
    low: float
    high: float
    start: Point
    end: Point
    buildings: tuple[Building, ...]

    @property
    def width(self):
        return self.high-self.low

    @property
    def length(self):
        return abs(self.end[0]-self.start[0]) + abs(self.end[1]-self.start[1])

    @property
    def tasks(self):
        return tuple(b for b in self.buildings if b.followup)


def grids(lx, ly, side):
    count = g1(lx, ly, side)
    nx = ceil(lx / side)
    result = tuple(Grid(y*nx+x+1, x*side, y*side, min((x+1)*side, lx), min((y+1)*side, ly))
                   for y in range(ceil(ly / side)) for x in range(nx))
    assert len(result) == count
    return result


def environment(config, regions, category, seed):
    if category == "deterministic":
        points = []
        rates = config.building_density_per_km2["mixed"]
        for i, g in enumerate(regions):
            n = round(rates[i % len(rates)] * g.area / 1e6)
            cols = max(1, ceil(np.sqrt(n)))
            rows = max(1, ceil(n/cols))
            points.extend(((g.xmin+(j % cols+.5)*(g.xmax-g.xmin)/cols,
                            g.ymin+(j // cols+.5)*(g.ymax-g.ymin)/rows),
                           int((j+1)*config.followup_probability) > int(j*config.followup_probability))
                          for j in range(n))
        return tuple(Building(i+1, p, f) for i, (p, f) in enumerate(points))
    rng = np.random.default_rng(np.random.SeedSequence([config.master_seed, CATEGORIES.index(category), seed]))
    rates = config.building_density_per_km2[category]
    if category == "clustered":
        cap = np.asarray(config.region_m)
        n = rng.poisson(rates * np.prod(cap) / 1e6)
        centers = rng.uniform(0, cap, size=(config.cluster_count, 2))
        points = []
        for _ in range(n):
            if rng.random() < config.cluster_uniform_fraction:
                points.append(rng.uniform(0, cap))
                continue
            p = centers[rng.integers(len(centers))]
            while True:
                candidate = rng.normal(p, config.cluster_sigma_m)
                if np.all((candidate >= 0) & (candidate < cap)):
                    points.append(candidate)
                    break
    else:
        points = []
        for i, g in enumerate(regions):
            rate = rates[i % len(rates)] if category == "mixed" else rates
            n = rng.poisson(rate*g.area/1e6)
            points.extend(rng.uniform([g.xmin, g.ymin], [g.xmax, g.ymax], size=(n, 2)))
    return tuple(Building(i+1, tuple(map(float, p)), bool(f))
                 for i, (p, f) in enumerate(zip(points, rng.random(len(points)) < config.followup_probability)))


def lanes(grid, buildings, config):
    along = 0 if config.scan_axis == "x" else 1
    cross = 1-along
    lower, upper = (grid.xmin, grid.ymin), (grid.xmax, grid.ymax)
    width = upper[cross] - lower[cross]
    edges = [lower[cross]+i*config.strip_spacing_m for i in range(ceil(width/config.strip_spacing_m))]
    edges.append(upper[cross])
    owned = [b for b in buildings if all(lower[i] <= b.point[i] < upper[i] for i in range(2))]
    buckets = [[] for _ in range(len(edges)-1)]
    for b in owned:
        i = min(len(buckets)-1, int((b.point[cross]-lower[cross])/config.strip_spacing_m))
        buckets[i].append(b)
    result = []
    for i, (low, high) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        a, b = list(lower), list(upper)
        a[cross] = b[cross] = (low+high)/2
        result.append(Lane(i, low, high, tuple(a), tuple(b),
                           tuple(sorted(buckets[i], key=lambda b: (b.point[along], b.id)))))
    return tuple(result)
