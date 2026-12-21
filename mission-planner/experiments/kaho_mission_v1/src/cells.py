"""Atomic camera and follow-up work items, independent of route execution."""
from dataclasses import dataclass
from math import ceil

Point = tuple[float,float]
Bounds = tuple[float,float,float,float]


@dataclass(frozen=True, slots=True)
class Cell:
    id: str
    grid: int
    column: int
    row: int
    bounds: Bounds
    center: Point
    area_m2: float


@dataclass(frozen=True, slots=True)
class Task:
    id: str
    grid: int
    cell: str
    kind: str
    point: Point
    weight_wu: float


def partition(grid, config):
    x0,y0,x1,y1 = grid.bounds
    dx = config.camera_footprint_m[0]*(1-config.cross_overlap)
    dy = config.camera_footprint_m[1]*(1-config.along_overlap)
    # Build disjoint responsibility cells. Actual camera footprints can overlap.
    for i in range(ceil((x1-x0)/dx)):
        left, right = x0+i*dx, min(x0+(i+1)*dx,x1)
        for j in range(ceil((y1-y0)/dy)):
            low, high = y0+j*dy, min(y0+(j+1)*dy,y1)
            yield Cell(f"G{grid.id}:{i}:{j}",grid.id,i,j,(left,low,right,high),
                       ((left+right)/2,(low+high)/2),(right-left)*(high-low))


def footprint(point, config):
    x,y = point
    w,h = config.camera_footprint_m
    return (max(0.,x-w/2),max(0.,y-h/2),min(config.area_m[0],x+w/2),min(config.area_m[1],y+h/2))


def union_area(rectangles):
    """Independent rectangle sweep over actual camera footprints."""
    xs = sorted({edge for r in rectangles for edge in (r[0],r[2])})
    area = 0.
    for a,b in zip(xs[:-1],xs[1:]):
        spans = sorted((y0,y1) for x0,y0,x1,y1 in rectangles if x0<b and x1>a)
        top, length = 0.,0.
        for bottom, high in spans:
            length += max(0.,high-max(bottom,top))
            top = max(top,high)
        area += (b-a)*length
    return area
