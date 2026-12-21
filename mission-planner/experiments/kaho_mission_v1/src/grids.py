"""Operational grids and exclusive static survey positions."""
from dataclasses import dataclass

from cells import Bounds


@dataclass(frozen=True, slots=True)
class Grid:
    id: int
    bounds: Bounds


def grid_layout(config):
    nx, ny = config.grid_shape
    w,h = config.area_m
    return tuple(Grid(1+y*nx+x,(x*w/nx,y*h/ny,(x+1)*w/nx,(y+1)*h/ny))
                 for y in range(ny) for x in range(nx))


@dataclass(slots=True)
class Position:
    """One survey position per grid, with a cursor that survives a sortie."""
    grid: Grid
    route: tuple
    remaining_wu: float
    remaining_tasks: int
    cursor: int = 0
    holder: int | None = None
    requested_s: float | None = None
    gap_since_s: float | None = None
    shortage_reported: bool = False
    block_reason: str | None = None
    started: bool = False

    @property
    def done(self):
        return self.cursor == len(self.route)
