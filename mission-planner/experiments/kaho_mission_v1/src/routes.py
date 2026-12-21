"""Lawnmower route plug-in. The simulator consumes only these operations."""
from collections import defaultdict
from dataclasses import dataclass
from math import dist

from cells import Point


@dataclass(frozen=True, slots=True)
class Operation:
    kind: str
    start: Point
    end: Point
    seconds: float
    power_mode: str
    task: str | None = None


def motion(kind, start, end, speed, power_mode):
    return Operation(kind,start,end,dist(start,end)/speed,power_mode)


def hold(kind, point, seconds, power_mode, task=None):
    return Operation(kind,point,point,seconds,power_mode,task)


def transit(start,end,config,kind):
    return motion(kind,start,end,config.travel_speed_mps,"travel")


def lawnmower(world, config):
    """Each camera center is visited once. The route is cursor-resumable."""
    by_grid = defaultdict(list)
    for c in world.cells:
        by_grid[c.grid].append(c)
    routes = {}
    for g in world.grids:
        cells = sorted(by_grid[g.id],key=lambda c:(c.column,c.row if c.column%2==0 else -c.row))
        actions = []
        previous = None
        for cell in cells:
            point = cell.center
            if previous and previous.column != cell.column:
                # Edge strips can end at slightly different longitudinal
                # centers only if column geometries differ. Both have the
                # same along-track grid partition in this route class.
                actions.extend((hold("turn",previous.center,config.turn_90_s,"turn"),
                                motion("transition",previous.center,point,config.survey_speed_mps,"survey"),
                                hold("turn",point,config.turn_90_s,"turn")))
            elif previous:
                actions.append(motion("scan",previous.center,point,config.survey_speed_mps,"survey"))
            actions.append(hold("capture",point,0.,"survey",cell.id))
            for task in world.followups.get(cell.id,()):
                if point != task.point:
                    actions.extend((hold("turn",point,config.turn_90_s,"turn"),
                                    motion("observation_transit",point,task.point,config.survey_speed_mps,"survey")))
                actions.append(hold("observation",task.point,config.observation_dwell_s,"hover",task.id))
                if point != task.point:
                    actions.extend((hold("turn",task.point,2*config.turn_90_s,"turn"),
                                    motion("observation_transit",task.point,point,config.survey_speed_mps,"survey"),
                                    hold("turn",point,config.turn_90_s,"turn")))
            previous = cell
        routes[g.id] = tuple(actions)
    return routes
