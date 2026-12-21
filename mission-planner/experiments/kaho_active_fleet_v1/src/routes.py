"""Construct and execute Cartesian lawnmower routes with explicit operations."""
from dataclasses import dataclass, replace
from math import dist, fsum

from environment import Config, Lane, Point

TOL = 1e-7


@dataclass(frozen=True, slots=True)
class Leg:
    kind: str
    start: Point
    end: Point
    seconds: float
    watts: float
    area_m2: float = 0.
    task_id: int | None = None

    @property
    def joules(self):
        return self.seconds*self.watts

    @property
    def distance_m(self):
        return dist(self.start, self.end)


@dataclass(frozen=True, slots=True)
class Route:
    lo: int
    hi: int
    ascending: bool
    forward: bool
    ready_s: float
    survey_s: float
    return_s: float
    joules: float
    battery_ok: bool
    deadline_ok: bool

    @property
    def finish_s(self):
        return self.ready_s+self.survey_s

    @property
    def feasible(self):
        return self.battery_ok and self.deadline_ok


def travel(kind, a, b, speed, power, width=0.):
    length = dist(a, b)
    return Leg(kind, a, b, length/speed, power, length*width)


def turn(point, quarter_turns, config):
    return Leg("turn", point, point, quarter_turns*config.turn_90_s, config.survey_power_w)


def lane_legs(lane: Lane, forward: bool, config: Config):
    a, b = (lane.start, lane.end) if forward else (lane.end, lane.start)
    along = 0 if config.scan_axis == "x" else 1
    cross = 1-along
    tasks = lane.tasks if forward else lane.tasks[::-1]
    output = []
    for task in tasks:
        projection = list(a)
        projection[along] = task.point[along]
        p = tuple(projection)
        output.append(travel("survey", a, p, config.survey_speed_mps, config.survey_power_w, lane.width))
        off_line = p[cross] != task.point[cross]
        if off_line:
            output.extend((turn(p, 1, config),
                           travel("observation_transit", p, task.point,
                                  config.survey_speed_mps, config.survey_power_w)))
        output.append(Leg("observe", task.point, task.point, config.followup_s,
                          config.survey_power_w, task_id=task.id))
        if off_line:
            output.extend((turn(task.point, 2, config),
                           travel("observation_transit", task.point, p,
                                  config.survey_speed_mps, config.survey_power_w),
                           turn(p, 1, config)))
        a = p
    output.append(travel("survey", a, b, config.survey_speed_mps, config.survey_power_w, lane.width))
    return tuple(output)


class Catalog:
    """Every contiguous lane block and four directions in the declared route class."""
    def __init__(self, lanes, config):
        self.config, self.lanes = config, lanes
        self.scans = [[lane_legs(lane, forward, config) for forward in (False, True)] for lane in lanes]
        durations = [fsum(s.seconds for s in scan[1]) for scan in self.scans]
        for a, b in self.scans:
            assert abs(fsum(s.seconds for s in a)-fsum(s.seconds for s in b)) <= TOL
        self.options = {}
        self.best = {}
        for lo in range(len(lanes)):
            for hi in range(lo+1, len(lanes)+1):
                span = dist(lanes[lo].start, lanes[hi-1].start)
                sweep = fsum(durations[lo:hi]) + span/config.survey_speed_mps + 2*(hi-lo-1)*config.turn_90_s
                key = lo, hi
                variants = tuple(self._screen(lo, hi, a, d, sweep)
                                 for a in (True, False) for d in (True, False))
                self.options[key] = variants
                self.best[key] = min((r for r in variants if r.feasible),
                                     key=lambda r: (r.finish_s, r.joules), default=None)

    def _screen(self, lo, hi, ascending, forward, sweep):
        c = self.config
        first, last = (lo, hi-1) if ascending else (hi-1, lo)
        exit_forward = forward == ((hi-lo) % 2 == 1)
        entry = self.scans[first][forward][0].start
        exit_point = self.scans[last][exit_forward][-1].end
        out = dist(c.base_m, entry)/c.travel_speed_mps
        back = dist(exit_point, c.base_m)/c.travel_speed_mps
        energy = (out+back)*c.travel_power_w + (c.setup_s+sweep)*c.survey_power_w + c.upload_j
        ready = out+c.setup_s
        route = Route(lo, hi, ascending, forward, ready, sweep, back, energy,
                      energy+c.safety_j <= c.initial_j+TOL, ready+sweep <= c.deadline_s+TOL)
        # With cheaper flight per metre, the triangle inequality makes a
        # feasible terminal budget sufficient for every earlier return check.
        if route.battery_ok and (c.travel_power_w/c.travel_speed_mps >
                                 c.survey_power_w/c.survey_speed_mps):
            spent, upload = 0., c.upload_j
            for leg in self.legs(route):
                spent += leg.joules
                if leg.kind in {"upload", "return"}:
                    upload = 0.
                retreat = dist(leg.end, c.base_m)/c.travel_speed_mps*c.travel_power_w
                if spent+retreat+upload+c.safety_j > c.initial_j+TOL:
                    return replace(route, battery_ok=False)
        return route

    def legs(self, route):
        c = self.config
        indices = range(route.lo, route.hi) if route.ascending else range(route.hi-1, route.lo-1, -1)
        forward = route.forward
        output = []
        for i in indices:
            strip = self.scans[i][forward]
            entry = strip[0].start
            if not output:
                output.append(travel("outbound", c.base_m, entry, c.travel_speed_mps, c.travel_power_w))
                if c.setup_s:
                    output.append(Leg("setup", entry, entry, c.setup_s, c.survey_power_w))
            else:
                previous = output[-1].end
                output.extend((turn(previous, 1, c),
                               travel("transition", previous, entry, c.survey_speed_mps, c.survey_power_w),
                               turn(entry, 1, c)))
            output.extend(strip)
            forward = not forward
        last = output[-1].end
        if c.upload_s:
            output.append(Leg("upload", last, last, c.upload_s, c.upload_power_w))
        output.append(travel("return", last, c.base_m, c.travel_speed_mps, c.travel_power_w))
        assert abs(fsum(leg.joules for leg in output)-route.joules) <= TOL
        assert abs(fsum(leg.seconds for leg in output if leg.kind not in {"upload", "return"})
                   -route.finish_s) <= TOL
        assert all(a.end == b.start for a, b in zip(output[:-1], output[1:]))
        return tuple(output)


def execute(legs, config):
    """Integrate event time and power. Refuse a leg that would prevent safe recovery."""
    c = config
    clock, energy, area, survey_end = 0., 0., 0., 0.
    point, visited, trace = c.base_m, [], []
    stop = None
    pending_upload_j = c.upload_j
    for leg in legs:
        if leg.start != point:
            raise ValueError("Disconnected waypoint")
        proposed_time = clock + leg.seconds
        if leg.kind not in {"upload", "return"} and proposed_time > c.deadline_s+TOL:
            stop = "deadline"
            break
        remaining_upload = 0. if leg.kind in {"upload", "return"} else pending_upload_j
        ret_j = dist(leg.end, c.base_m)/c.travel_speed_mps*c.travel_power_w
        if energy+leg.joules+ret_j+remaining_upload+c.safety_j > c.initial_j+TOL:
            stop = "battery"
            break
        clock, energy, point = proposed_time, energy+leg.joules, leg.end
        pending_upload_j = remaining_upload
        area += leg.area_m2
        if leg.task_id is not None:
            visited.append(leg.task_id)
        if leg.kind in {"survey", "observe"} and (leg.area_m2 > 0 or leg.task_id is not None):
            survey_end = clock
        trace.append((leg, clock, c.initial_j-energy))
    if stop and point != c.base_m:
        leg = travel("early_return", point, c.base_m, c.travel_speed_mps, c.travel_power_w)
        clock += leg.seconds
        energy += leg.joules
        trace.append((leg, clock, c.initial_j-energy))
    return dict(trace=trace, finished=stop is None, stop=stop, area_m2=area, task_ids=tuple(visited),
                energy_j=energy, remaining_j=c.initial_j-energy, returned_s=clock,
                last_work_s=survey_end, reserve_violation=energy+c.safety_j > c.initial_j+TOL)
