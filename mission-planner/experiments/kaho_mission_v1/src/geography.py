"""Reproducible building inventory and exact assignment to responsibility cells."""
from collections import defaultdict
from dataclasses import dataclass
from math import fsum

import numpy as np

from cells import Cell, Point, Task, partition
from grids import Grid, grid_layout


@dataclass(frozen=True, slots=True)
class Building:
    id: int
    point: Point
    followup: bool


@dataclass(frozen=True)
class World:
    grids: tuple[Grid,...]
    cells: tuple[Cell,...]
    buildings: tuple[Building,...]
    tasks: dict[str,Task]
    followups: dict[str,tuple[Task,...]]


def buildings(config, grids, seed):
    settings = config.buildings
    rng = np.random.default_rng(np.random.SeedSequence([config.master_seed,seed]))
    points = []
    if settings.layout == "clustered":
        limits = np.asarray(config.area_m)
        count = rng.poisson(settings.density_per_km2*np.prod(limits)/1e6)
        centers = rng.uniform(0,limits,(settings.clusters,2))
        for _ in range(count):
            if rng.random() < settings.uniform_fraction:
                points.append(rng.uniform(0,limits))
                continue
            center = centers[rng.integers(len(centers))]
            while True:
                candidate = rng.normal(center,settings.cluster_sigma_m)
                if np.all((candidate>=0)&(candidate<limits)):
                    points.append(candidate)
                    break
    else:
        for g in grids:
            x0,y0,x1,y1 = g.bounds
            density = settings.density_per_km2
            if settings.layout == "mixed":
                density *= settings.mixed_multipliers[(g.id-1)%len(settings.mixed_multipliers)]
            count = rng.poisson(density*(x1-x0)*(y1-y0)/1e6)
            points.extend(rng.uniform((x0,y0),(x1,y1),(count,2)))
    return tuple(Building(i,tuple(map(float,p)),bool(flag)) for i,(p,flag) in enumerate(
        zip(points,rng.random(len(points))<settings.followup_probability),1))


def make_world(config, seed):
    grids = grid_layout(config)
    cells = tuple(c for g in grids for c in partition(g,config))
    w,h = config.area_m
    assert abs(fsum(c.area_m2 for c in cells)-w*h) < 1e-7
    all_buildings = buildings(config,grids,seed)
    dx = config.camera_footprint_m[0]*(1-config.cross_overlap)
    dy = config.camera_footprint_m[1]*(1-config.along_overlap)
    nx,ny = config.grid_shape
    indices = {(c.grid,c.column,c.row):c for c in cells}
    tasks = {c.id:Task(c.id,c.grid,c.id,"coverage",c.center,c.area_m2/(config.survey_speed_mps*dx))
             for c in cells}
    followups = defaultdict(list)
    for b in all_buildings:
        if not b.followup:
            continue
        x,y = b.point
        gx,gy = min(nx-1,int(x/(w/nx))), min(ny-1,int(y/(h/ny)))
        grid = 1+gy*nx+gx
        x0,y0,*_ = grids[grid-1].bounds
        cell = indices[grid,int((x-x0)/dx),int((y-y0)/dy)]
        task = Task(f"B{b.id}",grid,cell.id,"followup",b.point,config.observation_dwell_s)
        tasks[task.id] = task
        followups[cell.id].append(task)
    return World(grids,cells,all_buildings,tasks,{k:tuple(sorted(v,key=lambda t:t.id)) for k,v in followups.items()})
