# Phase 1 results · Grid workload and active UAV requirement

**G5 was insufficient in 119 of 150 randomized missions** under the declared
waypoint route constraints. It matched the minimum in 31 and overestimated
none. In the deterministic four-grid example, G5 predicted five active UAVs
and the exact route-class minimum was seven. These results apply to the
synthetic scenario generator, provisional cost parameters, and fixed route
class described in the [model audit](MODEL_AUDIT.md).

## Deterministic example

G1 produced four disjoint 250,000 m² grids. Under G3 and G4, each grid had
1,355.15 WU of capacity per UAV. Energy was limiting. The grid totals were
4,925.00 WU by G2 and 7,731.51 WU by full single-block waypoint measurement.
The native G5 assignment was [1, 1, 1, 2] and the route-feasible minima were
[1, 2, 2, 2]. The G5 grid assignment completed 86.44% of the workload and
two assigned routes triggered an early battery return.

| Available active UAVs | Best complete-block plan workload | Full completion time (s) | Executed energy (Wh) |
|---:|---:|---:|---:|
| 3 | 55.63% | — | 171.11 |
| 4 | 70.46% | — | 230.35 |
| 5 | 85.08% | — | 289.93 |
| 6 | 95.53% | — | 329.31 |
| **7** | **100.00%** | **1,355.41** | **345.97** |

The best complete-block planner credits only full feasible route blocks. The
forced G5 allocation can accrue partial-strip progress before early return,
which explains its slightly higher coverage than the five-UAV complete-block
plan. At seven UAVs, the last return to base occurred at 1,410.65 s.

[Density heatmap](results/figures/01_building_density.pdf) · [Executed routes and initial assignments](results/figures/02_routes_and_assignments.pdf)

## Thirty seeds per environment

| Environment | Mean G2 (WU) | Mean waypoint workload (WU) | Mean underestimation¹ | G5 below / equal / above minimum | Overhead model below / equal / above |
|---|---:|---:|---:|---:|---:|
| Low | 4,098.83 | 4,858.54 | 15.62% | 0 / 30 / 0 | 0 / 30 / 0 |
| Medium | 4,607.33 | 6,693.75 | 31.13% | 30 / 0 / 0 | 0 / 30 / 0 |
| High | 5,774.83 | 10,892.04 | 46.96% | 29 / 1 / 0 | 23 / 7 / 0 |
| Mixed | 4,934.83 | 7,872.26 | 37.28% | 30 / 0 / 0 | 9 / 21 / 0 |
| Clustered | 4,913.00 | 7,791.54 | 36.90% | 30 / 0 / 0 | 4 / 25 / 1 |
| **All randomized** | | | **33.58%** | **119 / 31 / 0** | **36 / 113 / 1** |

¹ Average across missions of (waypoint workload − G2) / waypoint workload.
G2 underestimated all 600 randomized grid workloads. Predicted fleet sizes
ranged from 4 to 8 and exact route-class minima from 4 to 12. Across the
deterministic and randomized cases, the dynamic program agreed with exhaustive
enumeration on 309,248 grid cut partitions. Budget trials included the G5 count
and the two lower and higher counts, extending through the feasible boundary.
The native G5 assignments projected 446 individual battery violations across
randomized missions. The executor stopped early when needed. All 1,996 trials,
including separate stress tests, recorded zero executed battery-reserve
violations.

[Estimated versus observed workload](results/figures/03_estimated_vs_observed_workload.pdf) · [Predicted versus route-feasible fleet](results/figures/04_predicted_vs_feasible_fleet.pdf) · [Completion versus active fleet size](results/figures/05_completion_vs_fleet_size.pdf)

At fleet budgets beyond a case's last replay, the completion figure carries
forward a witnessed full-cover plan with the additional UAVs idle.

## What the overhead diagnostic explains

Every default full-grid route spent 90 s moving between adjacent strips.
The nine transitions also required 36 s of heading changes. Further turns
and repositioning came from off-strip follow-ups. In high density, mean total
turning time was 745.93 s per grid, including the 36 s at strip changes, and
mean off-strip transit was 443.37 s. G2 already included the observation
dwell. The omitted operations were substantial for the modeled routes.

The separate overhead model reproduced full single-block waypoint workloads
to floating-point precision. This is an accounting check because the two
calculations use the same geometry and provisional operation times. The
adjusted fleet estimate matched 113 of 150 minima, falling short in 36 and
exceeding it in one. A per-grid scalar can still hide an expensive strip or
an incompatible partition. Different sortie endpoints and retained connectors
also affect usable capacity once work is split.

## Isolated stress cases

| Case | G5 estimate | Route-class minimum | Observation |
|---|---:|---:|---|
| 18-minute survey deadline | 7 | 10 | Readiness and deadline constrain the initial allocation. |
| 60-second nominal endurance | Infeasible | Infeasible | No full cover exists within the route class. All available-budget trials are retained. |
| 20-second per-sortie upload | 5 | 8 | The model charges upload once. Its energy changes the feasible partition. |

## Assessment of G1–G5

- **G1 is supported for the implemented rectangular partition.** Counts and
  unique assignments match the geometry, including tested clipped edge cells.
  Polygonal and no-fly-zone coverage were outside this experiment.
- **G2 underestimates elapsed survey work in the tested model.** Its area and
  dwell terms account for useful work. Route transition, turning and
  observation access time explain the bias with the stated parameters.
  Calibrate the full incremental observation cost before treating the 5 s
  dwell as a field value.
- **G3 and G4 match the stated energy and survey-deadline algebra.** A grid
  centroid is a provisional proxy. Operational verification needs the actual
  entry and exit waypoints, segment powers, readiness and safe-return ledger.
- **G5 is supported as ceiling arithmetic under its stated assumptions.**
  Its output does not certify sufficiency for these waypoint routes. A
  defensible operational estimate requires feasible route assignments,
  including strip indivisibility and the per-UAV energy and deadline checks.

These simulations establish a conditional route-class minimum. They leave
global minimum fleet size under unrestricted trajectories, flight-time
and power calibration, physical concurrency, and integrated Mission Planner
performance unresolved. The 150 randomized missions describe this synthetic
generator. No settings in the manuscript were edited.

[Configuration](configs/default.yaml) · [Raw data](results/raw/) · [Verification](results/verification.json) · [Reproduction](README.md)
