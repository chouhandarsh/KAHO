# Phase 0 results · Multi-sortie mission execution

**All seven deterministic controls passed.** Battery retirement triggered
replacement naturally. A previously retired physical UAV could return to
service and finish the same grid from its saved cursor. The default
90-minute, six-aircraft configuration completed **93.76% of the reference
workload on average**, but none of its 30 missions finished every task by
the deadline. This is a result for the provisional simulator and fixed
FIFO dispatcher.

## Deterministic scenarios

| Scenario | Full completion | Sorties | Replacement launches | Measured outcome |
|---|---:|---:|---:|---|
| A · One sortie | 25 s | 1 | 0 | Two cells completed and the UAV landed at 40 s. |
| B · Ready replacement | 60 s | 2 | 1 | Battery guard triggered retirement at 25 s. The successor resumed without duplicate credit. Interruption was 35 s. |
| C · No ready replacement | Unfinished | 1 | 0 | Two of three cells completed. One shortage and a 75 s deadline-censored interruption were recorded. |
| D · Aircraft reuse | 105 s | 2 | 1 | The same physical UAV landed at 40 s, finished charging at 70 s and flew sortie 2. |
| E · Simultaneous requests | 108.69 s | 4 | 2 | Two UAVs retired together at 27.07 s. One ready substitute launched immediately. One shortage and a servicing queue occurred. |
| F · Energy-infeasible launch | Unfinished | 0 | 0 | The dispatcher rejected the first sortie. Available energy could not cover the first observation and safe return. |
| G · Short mission | 5 s | 1 | 0 | One cell completed with zero battery retirements or handoff events. |

The independently calculated Control B times matched exactly, including
the 85 s final recovery and 10,000 J total flight energy. [Analytical timeline](SIMULATOR_VALIDATION.md#analytical-timeline) · [Raw controlled results](results/raw/controls.csv)

## Pilot matrix

The study ran **480 missions**, with 30 independent map seeds per setting
and matching seeds reused across settings. The default uses four active
positions, two initially idle UAVs, a 90-minute deadline, 30-minute nominal
endurance and 10-minute nominal servicing. All other rows vary the stated
factor from the default.

| Setting | Full missions / 30 | Mean work completed | Mean sorties | Mean replacements | Mean shortages |
|---|---:|---:|---:|---:|---:|
| Default | 0 | 93.76% | 12.00 | 8.00 | 7.63 |
| Deadline 30 min | 0 | 38.58% | 6.00 | 2.00 | 2.00 |
| Deadline 60 min | 0 | 70.16% | 10.00 | 6.00 | 6.00 |
| Deadline 120 min | 24 | 99.92% | 15.13 | 11.13 | 8.87 |
| Endurance 20 min | 0 | 63.23% | 14.00 | 10.00 | 10.00 |
| Endurance 40 min | 12 | 99.45% | 11.97 | 7.97 | 5.70 |
| Service 5 min | 30 | 100.00% | 15.13 | 11.13 | 2.90 |
| Service 20 min | 0 | 70.16% | 10.00 | 6.00 | 6.00 |
| Low uniform workload | 30 | 100.00% | 12.00 | 8.00 | 6.00 |
| High uniform workload | 0 | 78.53% | 12.00 | 8.00 | 8.00 |
| Mixed-density workload | 0 | 91.48% | 12.00 | 8.00 | 7.00 |
| Clustered workload | 0 | 91.37% | 12.00 | 8.00 | 7.13 |
| Four physical UAVs | 0 | 77.99% | 10.00 | 6.00 | 8.00 |
| Five physical UAVs | 0 | 86.15% | 11.00 | 7.00 | 7.90 |
| Seven physical UAVs | 0 | 96.81% | 13.00 | 9.00 | 6.17 |
| Direct charge, 10 min | 30 | 100.00% | 15.13 | 11.13 | 4.97 |

Across all pilots, 126 missions finished and 354 missed the deadline.
The simulator recorded 5,741 sorties, 4,392 battery retirements, 3,821
replacement launches, and 3,128 reserve shortages. Every pilot launched a
replacement. At least one physical UAV flew again in 450 of 480 missions.
There were zero executed battery-safety violations and zero late
observations. These are simulator checks, independent of whether a mission
finished by the deadline.

The 11 settings with zero completions above missed the deadline on all
tested seeds under this dispatcher. They differ from Control F, where the
first requested waypoint could not execute within the modeled energy
budget. The study did not search alternative route and allocation policies
or prove that any of those pilot fleets was inherently infeasible. The
90-minute physical fleet sweep increased work completion from 77.99% at
four aircraft to 96.81% at seven, with zero full completions at all four
tested counts.

In the default representative mission, seed 0, the fleet launched 12
sorties and spent 690.28 Wh. It had 4,987.75 aircraft-seconds of travel and
9,486.00 of productive survey. Work completion was 91.07%, with 83
uncaptured cells and 18 unfinished follow-ups. The independent camera
footprint union covered 92.65% due to neighboring footprint overlap. The
last recovery was at 5,493.01 s. The logged interruptions totaled
7,214.98 grid-seconds, including two censored gaps.

Changing the nominal servicing scheme changed the queue and therefore
completion. The 5-minute swap/charge case and the 10-minute direct charge
case each completed 30 of 30 missions, at mean successful times 4,622.74
and 4,903.48 s respectively. The setup models different resource paths and
fixed handling times. These results do not establish a real-world
preference between swapping and charging.

[All metrics by setting](results/summary.csv) · [All mission-level rows](results/raw/missions.csv) · [Individual event logs](results/events/)

## Figure set

1. [Geography and executed routes](results/figures/01_geography_and_routes.pdf)
2. [Battery energy versus time](results/figures/02_battery_energy.pdf)
3. [UAV activity](results/figures/03_uav_activity.pdf)
4. [Active positions and aircraft availability](results/figures/04_active_and_available.pdf)
5. [Remaining workload](results/figures/05_remaining_work.pdf)
6. [Replacement launches versus workload](results/figures/06_replacements_vs_workload.pdf)
7. [Completion versus physical fleet size](results/figures/07_completion_vs_physical_fleet.pdf)

All figures also have 600-DPI PNG counterparts. The single-mission plots
use the predefined default seed 0. The workload plot compares the matched
workload-only variants. All five of those settings launched eight replacements
per seed, even though requests and work completion varied. The fleet plot holds active positions and operating
conditions fixed while changing the physical fleet.

## Interpretation and limitations

The controls support the simulator's timing, physical identity, duplicate
credit prevention, battery ledger and finite servicing logic. The pilot
shows that nominal endurance alone does not represent completion capacity
for a multi-sortie mission. Travel, return reserve, ground service and
availability of a substitute determine how much time reaches the survey.

Flight calibration is still needed for the effective footprint and image
quality, UAV power and useful battery capacity, turn and inspection times,
return performance under wind, charger taper and concurrency, and
turnaround times. The current model assumes an unobstructed level plane,
fixed single-position grids, independent simultaneous flights, FIFO
dispatch, one explicit route planner and a perfect synthetic observation
ledger. It establishes neither fleet optimality nor a gain from a KAHO
allocation or transfer policy. [Model assumptions](MODEL_ASSUMPTIONS.md) · [Verification record](results/verification.json) · [Reproduction commands](README.md)
