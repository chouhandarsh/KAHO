# Phase 2A results

The simulator completed all ten controlled missions with every prescribed observation credited once. It supported concurrent work in one grid, direct field-to-field assistance, and retirement without interrupting the other aircraft. The paired engineering pilots exposed incomplete coverage at the mission deadline. The independent 2D trajectory audit also found close approaches under the modeled routes.

## Controlled scenarios

| Case | Observations | Completion (s) | Measured result |
| --- | ---: | ---: | --- |
| A | 2/2 | 25.00 | Matched the Phase 0 observations and operation trace. Landing at 40 s consumed 4,000 J. |
| B | 6/6 | 75.00 | Two UAVs flew overlapping-in-time scan legs on different cell blocks in the same grid. |
| C | 23/23 | 249.07 | A field UAV joined 14.14 s after its dispatch. Completion was 66.00 s earlier than in the matched run without field help. |
| D | 47/47 | 341.54 | Two helpers were dispatched at 231.18 s to distinct work. They arrived at 253.54 s and 262.80 s. Completion was 147.46 s earlier than in the matched run without help. |
| E | 10/10 | 175.00 | One of three UAVs retired at 70.00 s while both peers were actively scanning. Its two unfinished cells were absorbed by the incumbents. The fourth aircraft remained at base and no reserve was requested. |
| F | 23/23 | 315.07 | A field UAV completed its own grid but lacked sufficient energy to execute the candidate survey blocks and retain return and landing energy. |
| G | 24/24 | 105.00 | A scripted priority update at 82 s revoked the distant helper's reservation. A nearer helper observed the reassigned final cell at 95 s. The grid completed at 105 s and the original helper reached its already-booked arrival point at 120 s before returning. |
| H | 44/44 | 304.72 | A helper arrived at 200.00 s as another UAV retired from the same grid. The arriving aircraft credited its assigned cell, the other incumbent continued, and no reserve was launched. |
| I | 47/47 | 394.80 | Two helpers requested the same starting cell in the same event batch. UAV 1 obtained the reservation and UAV 3 was rejected. |
| J | 23/23 | 110.00 | The helper could fly the requested segment safely, but travel would leave that final cell later than incumbent completion. Its rejection preserved the matched completion time and energy. |

Scenario D used 123.64 kJ with assistance and 129.72 kJ without it. These are mission-specific outcomes under the stated geometry and power model. They combine any changes in movement and recovery across all physical aircraft. The differences show why real arrival time and repositioning matter when allocating the remaining work.

## Four-grid integration pilots

The three matched mixed-density seeds have four initial active aircraft and two initial reserves, a 90-minute deadline and the Phase 0 default camera and flight assumptions. Completed percentages below are weighted WU. Observations count both primary camera captures and supplementary follow-ups.

| Seed | Observations, assist / no assist | Completed WU, assist / no assist | Difference (percentage points) | Field dispatches |
| --- | ---: | ---: | ---: | ---: |
| 290 | 799/866 · 740/866 | 93.65% · 87.03% | +6.62 | 3 |
| 291 | 739/877 · 710/877 | 85.75% · 82.28% | +3.47 | 1 |
| 292 | 712/869 · 712/869 | 82.97% · 82.97% | 0.00 | 0 |

All six pilot runs still had unfinished work at 5,400 s. The two assisted runs with additional credited work also used more modeled flight energy than their paired runs. Seed 292 had identical task completion and energy across the pair. These three engineering pilots show that the policy can make meaningful work assignments under the larger simulated workload. They do not provide an estimate of policy effectiveness across independent operating environments.

## Verification and readiness

- Ledger replay verified exact ownership transitions, observation coordinates and times, and conservation in all 19 new runs. Each completed control covered the full model region in the independent camera-footprint audit. No task was double credited, lost, or credited after the deadline. Every flown operation retained the required return and landing energy.
- The disabled multi-helper integration replayed 52 Phase 0 cases and 38 Phase 1 cases. All 90 metric records matched, and their independently regenerated compressed log SHA-256 digests matched the archives. The single-aircraft Scenario A also matched on the new execution path.
- The independent separation analysis found 62 modeled operation overlaps under 10 m in the A–J controls. Thirteen intervals had their closest approach away from the base. Different task assignments can still intersect in space. The counts represent segment overlaps and can include adjacent intervals of the same encounter.

**Readiness.** The task ledger, guarded retirement, and timed assignment interface are ready for a potential-game comparison **inside this simulator**. The current route forecaster protects the active cell block and searches contiguous subsets, with no guarantee of global assignment optimality. Field use would require a deconfliction model and validation of physical separation, timing and energy against flight evidence.

## Evidence

- [Per-run metrics](results/summary.csv), [independent verification](results/raw/verification.json), [test log](results/raw/tests.log), [archived replay records](results/raw/legacy_replay.csv) and [trajectory overlap intervals](results/raw/trajectory_conflicts.csv).
- [Before assistance](results/figures/01_before_assistance.pdf), [routes after assistance](results/figures/02_after_assistance.pdf), [distinct assignments](results/figures/03_distinct_assignments.pdf), [remaining workload](results/figures/04_remaining_workload.pdf), [UAV activity](results/figures/05_uav_activity.pdf) and [concurrent retirement](results/figures/06_concurrent_retirement.pdf). Each figure has a 600 DPI PNG alongside its vector PDF.
