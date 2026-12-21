"""G1–G5 from the manuscript, in seconds, joules, metres and WU."""
from math import ceil, isfinite


def _nonnegative(*values):
    if any(not isfinite(x) or x < 0 for x in values):
        raise ValueError("Expected finite nonnegative arguments")


def _positive(*values):
    _nonnegative(*values)
    if any(x == 0 for x in values):
        raise ValueError("Expected strictly positive arguments")


def g1(lx, ly, side):
    _nonnegative(lx, ly)
    _positive(side)
    return ceil(lx / side) * ceil(ly / side)


def g2(area, reference_speed, spacing, followup_s, estimated_tasks_per_m2):
    _positive(reference_speed, spacing)
    _nonnegative(area, followup_s, estimated_tasks_per_m2)
    return area / (reference_speed * spacing) + followup_s * area * estimated_tasks_per_m2


def g3(initial_j, outbound_j, return_j, upload_j, safety_j, survey_w):
    _nonnegative(initial_j, outbound_j, return_j, upload_j, safety_j)
    _positive(survey_w)
    return max(0., initial_j - outbound_j - return_j - upload_j - safety_j) / survey_w


def g4(rate_wu_s, energy_s, deadline_s, ready_s):
    _nonnegative(rate_wu_s, energy_s, deadline_s, ready_s)
    return rate_wu_s * min(energy_s, max(0., deadline_s - ready_s))


def g5(grid_workloads, grid_capacities):
    """Return per-grid counts and their sum. None denotes G5 infeasibility."""
    counts = []
    for work, capacity in zip(grid_workloads, grid_capacities, strict=True):
        _nonnegative(work, capacity)
        counts.append(0 if work == 0 else None if capacity == 0 else ceil(work / capacity))
    return counts, None if None in counts else sum(counts)
