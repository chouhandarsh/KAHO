"""Independent reconciliation of logged task, timing, geometry and energy evidence."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import dist, fsum, isclose, prod

import phase_bridge  # verify and expose the archived simulation primitives
from battery import EPS, return_cost
from cells import footprint, union_area


@dataclass(frozen=True)
class Leg:
    uav: int
    grid: int
    kind: str
    start_s: float
    end_s: float
    start: tuple
    end: tuple

    def at(self, time):
        fraction = (time - self.start_s) / (self.end_s - self.start_s)
        return tuple(a + fraction * (b - a) for a, b in zip(self.start, self.end))


def reconcile(mission, *, separation_m=10.):
    config = mission.config
    tasks = mission.world.tasks
    status = dict.fromkeys(tasks, ('PENDING', None))
    credited = {}
    reservations = defaultdict(set)
    flights = {}
    ended = {}
    legs = defaultdict(list)
    used = []
    logged_uploads = []
    for event in mission.log.rows:
        kind = event['event']
        uid = event['uav']
        key = event.get('task')
        if kind == 'task_state':
            owner = event['owner']
            a, b = event['previous'], event['status']
            assert event['grid'] == tasks[key].grid
            assert status[key] == (a, None if a == 'PENDING' else owner)
            assert (a, b) in {('PENDING', 'RESERVED'), ('RESERVED', 'PENDING'),
                              ('RESERVED', 'IN_PROGRESS'), ('IN_PROGRESS', 'COMPLETED')}
            if b == 'RESERVED':
                reservations[owner].add(key)
                assert {tasks[task].grid for task in reservations[owner]} == {event['grid']}
            if b in ('PENDING', 'COMPLETED'):
                reservations[owner].remove(key)
            status[key] = b, None if b in ('PENDING', 'COMPLETED') else owner
        elif kind == 'op_start':
            assert uid not in flights
            if key:
                assert status[key] == ('IN_PROGRESS', uid)
            flights[uid] = event
        elif kind == 'op_end':
            start = flights.pop(uid)
            ended[uid] = event
            point = event['x_m'], event['y_m']
            assert start['kind'] == event['kind'] and start['task'] == key and start['grid'] == event['grid']
            assert point == tuple(start['end'])
            assert isclose(start['time_s'] + start['duration_s'], event['time_s'], abs_tol=EPS)
            energy = start['power_w'] * (event['time_s'] - start['time_s'])
            assert isclose(energy, event['used_j'], abs_tol=1e-7)
            assert isclose(start['battery_j'] - event['used_j'], event['battery_j'], abs_tol=1e-7)
            assert event['battery_j'] >= config.safe_j + return_cost(point, config) - EPS
            if start['duration_s'] > 0:
                legs[uid].append(Leg(uid, event['grid'], start['kind'], start['time_s'], event['time_s'],
                                     (start['x_m'], start['y_m']), point))
            used.append(energy)
        elif kind == 'task_done':
            last = ended[uid]
            task = tasks[key]
            assert key not in credited and status[key] == ('COMPLETED', None)
            assert last['task'] == key and last['time_s'] == event['time_s'] <= config.deadline_s
            assert (event['x_m'], event['y_m']) == task.point
            assert event['grid'] == task.grid and event['weight_wu'] == task.weight_wu
            expected_duration = config.observation_dwell_s if task.kind == 'followup' else 0.
            assert last['duration_s'] == expected_duration
            credited[key] = event['time_s'], uid, event['sortie']
        elif kind.startswith('upload_'):
            logged_uploads.append(event)
    assert not flights and not any(reservations.values()) and not logged_uploads
    assert credited == mission.ledger.completed
    assert {key for key, (state, _) in status.items() if state == 'COMPLETED'} == credited.keys()
    covered = [footprint(tasks[key].point, config) for key in credited if tasks[key].kind == 'coverage']
    area = union_area(covered)
    coverage_complete = isclose(area, prod(config.area_m), abs_tol=1e-7)
    if len(credited) == len(tasks):
        assert coverage_complete
    clashes, separation = trajectory_conflicts(legs, separation_m, config.base_m)
    return dict(checked_events=len(mission.log.rows), task_count=len(tasks), observations=len(credited),
                covered_area_m2=area, full_geometric_coverage=coverage_complete, energy_j=fsum(used),
                separation_threshold_m=separation_m, minimum_horizontal_m=separation,
                separation_intervals=len(clashes), away_from_base_intervals=sum(not x['at_base'] for x in clashes),
                zero_duplicate_credit=True, zero_lost_tasks=True, zero_late_observations=True,
                energy_guard_passed=True, knowledge_uploads=0), clashes, legs


def simultaneous_minimum(a, b, start, end):
    left_a, left_b = a.at(start), b.at(start)
    right_a, right_b = a.at(end), b.at(end)
    left = tuple(x - y for x, y in zip(left_a, left_b))
    change = tuple((x - y) - old for x, y, old in zip(right_a, right_b, left))
    norm = sum(x * x for x in change)
    fraction = min(1., max(0., -sum(a * b for a, b in zip(left, change)) / norm)) if norm else 0.
    time = start + fraction * (end - start)
    return time, dist(a.at(time), b.at(time))


def trajectory_conflicts(legs, threshold, base):
    """2D continuous separation for positive-duration overlapping airborne segments."""
    clashes = []
    minimum = None
    for id_a, id_b in combinations(sorted(legs), 2):
        first, second = iter(legs[id_a]), iter(legs[id_b])
        a, b = next(first, None), next(second, None)
        while a and b:
            start, end = max(a.start_s, b.start_s), min(a.end_s, b.end_s)
            if start < end:
                time, separation = simultaneous_minimum(a, b, start, end)
                minimum = separation if minimum is None else min(separation, minimum)
                if separation < threshold:
                    clashes.append(dict(uav_a=id_a, uav_b=id_b, kind_a=a.kind, kind_b=b.kind,
                                        overlap_start_s=start, overlap_end_s=end, closest_s=time,
                                        minimum_horizontal_m=separation,
                                        at_base=dist(a.at(time), base) <= EPS and dist(b.at(time), base) <= EPS))
            end_a, end_b = a.end_s, b.end_s
            if end_a <= end_b:
                a = next(first, None)
            if end_b <= end_a:
                b = next(second, None)
    return clashes, minimum
