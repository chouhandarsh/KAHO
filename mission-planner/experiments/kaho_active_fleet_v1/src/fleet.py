"""Exact static allocation over contiguous lawnmower blocks."""
from dataclasses import dataclass
from itertools import accumulate
from math import fsum

from routes import Route, TOL


@dataclass(frozen=True, slots=True)
class Plan:
    completed_wu: float = 0.
    finish_s: float = 0.
    energy_j: float = 0.
    routes: tuple = ()

    def extend(self, other):
        return Plan(self.completed_wu+other.completed_wu, max(self.finish_s, other.finish_s),
                    self.energy_j+other.energy_j, self.routes+other.routes)


def route_plan(grid_id, route: Route, work):
    return Plan(work, route.finish_s, route.joules, ((grid_id, route),))


def preferable(a, b):
    if b is None or a.completed_wu > b.completed_wu+TOL:
        return True
    return (abs(a.completed_wu-b.completed_wu) <= TOL
            and (a.finish_s, a.energy_j, len(a.routes)) < (b.finish_s, b.energy_j, len(b.routes)))


def grid_plans(grid_id, catalog, weights):
    """DP across strip indices and exact launched count. Skips enable partial coverage."""
    n = len(weights)
    prefix = list(accumulate(weights, initial=0.))
    dp = [{0: Plan()}]
    for stop in range(1, n+1):
        best = dict(dp[-1])
        for start in range(stop):
            candidate = catalog.best[start, stop]
            if candidate is None:
                continue
            block = route_plan(grid_id, candidate, prefix[stop]-prefix[start])
            for k, state in dp[start].items():
                plan = state.extend(block)
                if preferable(plan, best.get(k+1)):
                    best[k+1] = plan
        dp.append(best)
    return dp[-1]


def enumerate_cuts(catalog):
    """Brute force all 2**(n-1) full-cover contiguous partitions."""
    n = len(catalog.lanes)
    if not n:
        return {0}, 1
    feasible_counts = set()
    for mask in range(1 << (n-1)):
        cuts = [0] + [j for j in range(1,n) if mask & (1 << (j-1))] + [n]
        if all(any(r.feasible for r in catalog.options[i, j]) for i, j in zip(cuts[:-1], cuts[1:])):
            feasible_counts.add(len(cuts)-1)
    return feasible_counts, 1 << (n-1)


def combine(grid_options):
    """Convolve grid counts where each aircraft is committed to one grid."""
    states = {0: Plan()}
    for options in grid_options:
        updated = {}
        for before, a in states.items():
            for added, b in options.items():
                k, plan = before+added, a.extend(b)
                if preferable(plan, updated.get(k)):
                    updated[k] = plan
        states = updated
    return states


def within_budget(options, budget):
    best = None
    for count, plan in options.items():
        if count <= budget and preferable(plan, best):
            best = plan
    return best


def forced_allocation(grid_id, catalog, predicted_count, analytical_weights, options):
    """Exercise the G5 per-grid assignment. Log whole-grid attempts even when infeasible."""
    n = len(analytical_weights)
    if not predicted_count or not n:
        return ()
    full = within_budget(options, predicted_count)
    if abs(full.completed_wu-fsum(analytical_weights)) <= TOL:
        return full.routes
    k = min(n, predicted_count)
    cumulative = list(accumulate(analytical_weights, initial=0.))
    cuts = [0]
    for i in range(1, k):
        target = cumulative[-1]*i/k
        cuts.append(min(range(cuts[-1]+1, n-(k-i)+1), key=lambda j: (abs(cumulative[j]-target), j)))
    cuts.append(n)
    routes = []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        chosen = min(catalog.options[lo,hi], key=lambda r: (not r.feasible, not r.battery_ok,
                                                           r.joules, r.finish_s))
        routes.append((grid_id, chosen))
    return tuple(routes)
