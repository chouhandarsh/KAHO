# Phase 1 results · Battery-aware retirement and preservation

Phase 1 ran **2,070 matched policy cases**, with 30 independent final
mission seeds per setting. **All 30 original Phase 0 default missions
reproduced byte for byte before the final policies were frozen.** The
original Dynamic-NoKT predictive guard is the baseline.

## 1. Battery utilization

Under the same lightweight-upload requirement, Dynamic-KAHO left less
unused landing energy than the guarded 25% and 30% fixed policies. At 20%,
the mandatory guard intervened at every fixed-policy retirement in the
default trials, and the fixed and dynamic policies produced the same
outcomes there. The practical value of a dynamic threshold over a fixed
setting depends on how often the physical/preservation guard already
controls the decision. This is evidence from the simulated flight
envelope.

| Default at 10 Mbps | Completed / 30 | Productive survey (s) | Work (%) | Retiring landing excess (J) | Fixed guard overrides | Preservation (J) |
|---|---:|---:|---:|---:|---:|---:|
| Fixed-20-KAHO | 0 | 9,791.10 | 94.148 | 1,192.15 | 9.67 | 173.59 |
| Fixed-25-KAHO | 0 | 9,754.93 | 93.813 | 1,987.50 | 6.63 | 173.00 |
| Fixed-30-KAHO | 0 | 9,439.43 | 91.131 | 13,183.38 | 0.00 | 178.98 |
| Dynamic-NoKT | 0 | 9,793.23 | 94.157 | 1,178.78 | 0.00 | 0.00 |
| Dynamic-FullModel | 0 | 9,562.30 | 92.333 | 1,212.95 | 0.00 | 57,170.90 |
| Dynamic-KAHO | 0 | 9,791.10 | 94.148 | 1,192.15 | 0.00 | 173.59 |
| Fixed-20-NoKT | 0 | 9,793.23 | 94.157 | 1,178.78 | 9.67 | 0.00 |
| Fixed-25-NoKT | 0 | 9,756.53 | 93.816 | 1,979.75 | 6.53 | 0.00 |
| Fixed-30-NoKT | 0 | 9,440.50 | 91.138 | 13,201.33 | 0.00 | 0.00 |

Values are seed means except the completion count. Landing excess uses
battery-triggered returns only, after any upload cost, and excludes return
events for completed work or deadline-driven stops. Fixed overrides are
counted when mandatory protection stops a mission leg before the fixed
threshold would have triggered.

| Difference, first minus second | Productive survey (s) | Work (pp) | Retiring landing excess (J) |
|---|---:|---:|---:|
| Dynamic-KAHO − Fixed-20-KAHO | +0.000 [+0.000, +0.000] | +0.0000 [+0.0000, +0.0000] | +0.00 [+0.00, +0.00] |
| Dynamic-KAHO − Fixed-25-KAHO | +36.167 [+23.132, +53.267] | +0.3342 [+0.2162, +0.4897] | -795.35 [-1015.59, -595.94] |
| Dynamic-KAHO − Fixed-30-KAHO | +351.667 [+313.098, +390.569] | +3.0167 [+2.6663, +3.3815] | -11991.23 [-12525.77, -11419.59] |
| Dynamic-KAHO − Dynamic-NoKT | -2.133 [-5.333, +0.000] | -0.0098 [-0.0244, +0.0000] | +13.37 [-11.00, +45.81] |
| Dynamic-KAHO − Dynamic-FullModel | +228.800 [+190.528, +268.072] | +1.8148 [+1.5327, +2.1301] | -20.80 [-161.56, +116.53] |

Brackets give paired 95% bootstrap intervals across seeds. Work differences
are percentage points (pp). The [paired table](results/paired_differences.csv)
also gives medians, standard deviations, sample sizes and the matched NoKT
factorial contrasts.

## 2. Additional preservation energy

At 10 Mbps the zero-serialization wire energy is **17.6416 J** for the
lightweight package and **5,743.677568 J** for the full model. Applying
the archived laptop serialization durations with 150 W assumed inclusive
serialization power yields 17.9581 J and 5,774.8385 J per successful attempt
respectively. These are modeled airborne costs.

In the default missions, Dynamic-KAHO used **173.59 J**
and **1.086 aircraft-seconds** for preservation
per seed. The NoKT baseline spent zero on preservation. Total flight energy
can move by a different amount because the two policies can execute
different survey and return operations. The paired total flight-energy
change versus NoKT was +30.31 [-319.06, +342.97] J.

## 3. Savings relative to the full model

At equal 10 Mbps and one successful transfer, the lightweight package saved
**5,726.036 J** and **35.7877 s** in the zero-serialization wire reference.
Across default missions, it saved **56,997.31 J (99.70%)**
and **356.36 aircraft-seconds** of total modeled preservation, including
serialization. The paired changes, lightweight minus full, were
-56997.31 [-57572.99, -56418.61] J and -356.36 [-359.96, -352.74] s.
The mission totals include differences in the number of retirements.

## 4. Mission performance relative to NoKT

Default Dynamic-KAHO completed **94.1477%**
of work versus **94.1575%** for NoKT.
The paired workload difference was **-0.0098 [-0.0244, +0.0000] pp**.
The productive duration difference was -2.133 [-5.333, +0.000] s.
None of the default policies completed a full mission among these seeds.
For each default policy, 0 of 30 gives a 95% Wilson interval of
[0, 11.35]% for
the completion proportion.
The default results show a small workload cost in exchange for modeled
preservation. They do not establish practical equivalence or detector benefit.
In the complete-mission sensitivities below, success depends on the service,
deadline and power settings as well as the preservation cost.

## 5. When communication becomes expensive

| Mbps | KAHO wire energy / attempt (J) | Full wire energy / attempt (J) | KAHO work (%) | Full work (%) | Full acknowledged uploads / mission |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 1,764.16 | 574,367.76 | 93.672 | 94.157 | 0.00 |
| 0.5 | 352.83 | 114,873.55 | 94.034 | 40.029 | 12.00 |
| 1 | 176.42 | 57,436.78 | 94.082 | 69.351 | 12.00 |
| 5 | 35.28 | 11,487.36 | 94.148 | 90.483 | 9.97 |
| 10 | 17.64 | 5,743.68 | 94.148 | 92.333 | 9.90 |
| 20 | 8.82 | 2,871.84 | 94.150 | 93.290 | 9.90 |

NoKT completed 94.157% of work on
these same maps. At 0.1 Mbps full-state transmission alone exceeds the
entire 270 kJ pack. It was skipped, so the near-NoKT workload in that
cell reflects safe fallback with **zero preserved full states**.
At 0.5 and 1 Mbps the full transfers were often possible, but consumed
large fractions of the pack and reduced completed work. The lightweight
wire burden remained much smaller and still reduced work at the slowest rate.

| Setting | NoKT work (%) | Full work (%) | KAHO work (%) | Finished NoKT / Full / KAHO |
|---|---:|---:|---:|---:|
| 20-minute endurance | 63.757 | 60.532 | 63.748 | 0 / 0 / 0 |
| 40-minute endurance | 99.592 | 99.355 | 99.589 | 14 / 12 / 14 |
| 60-minute deadline | 70.634 | 68.783 | 70.621 | 0 / 0 / 0 |
| 120-minute deadline | 99.956 | 99.760 | 99.956 | 27 / 19 / 27 |
| Low uniform workload | 100.000 | 100.000 | 100.000 | 30 / 30 / 30 |
| High uniform workload | 79.261 | 77.210 | 79.261 | 0 / 0 / 0 |
| Mixed workload | 92.001 | 90.392 | 92.001 | 0 / 0 / 0 |
| Clustered workload | 90.302 | 88.730 | 90.295 | 0 / 0 / 0 |
| 5-minute service | 100.000 | 100.000 | 100.000 | 30 / 30 / 30 |
| Direct charging | 100.000 | 100.000 | 100.000 | 30 / 30 / 30 |
| Current checkpoint cached | 94.157 | 94.157 | 94.157 | 0 / 0 / 0 |
| No link | 94.157 | 94.157 | 94.157 | 0 / 0 / 0 |
| 25% configured attempt dropout | 94.157 | 92.458 | 94.148 | 0 / 0 / 0 |
| Zero serialization | 94.157 | 92.349 | 94.148 | 0 / 0 / 0 |
| 250 ms setup and 200 W uplink | 94.157 | 92.006 | 94.134 | 0 / 0 / 0 |

All rows have 30 matched seeds. The default 10-minute swap service is in the
first table. Five-minute service and direct charging are separate settings,
so their effects are not attributed to knowledge preservation. The cached
and no-link settings charged zero preservation energy. Failed transmissions
in the dropout setting were counted separately from successful acknowledgments
and never marked the checkpoint cached. Across those 30 missions KAHO logged
220 acknowledgments and
70 failed attempts. The full
model logged 225
acknowledgments and 72
failed attempts. [Raw causes](results/failure_causes.csv)

Both continuity clocks were kept. The original Control B produced a
15 s resumption delay and 35 s observation interruption. In default
Dynamic-KAHO missions, mean route delay was
111.63 grid-min and mean observation
interruption was 113.73
grid-min, including deadline-censored intervals. They are elapsed service
metrics, not a comparison of detection quality. [Individual intervals](results/raw/interruptions.csv)

## 6. Support for Eqs. (18)–(21)

Independent rational references verified the transmission time, energy,
return threshold and battery percentage at seven distances and six
bandwidths. The simulator enforced predictive return feasibility and
retirement independently of successor availability. There were **zero
executed safety violations** and zero observations after the deadline.
These checks support the algebra and simulator implementation under the
assumptions. They provide no direct calibration of the equations on a
physical UAV or radio link. [Analytical validation](ANALYTICAL_VALIDATION.md)

## 7. Hardware measurements still needed

Measure airborne serialization time and concurrent compute/flight power,
inclusive transmitter and hover power, usable energy and landing reserve,
return energy under wind, end-to-end effective bandwidth, setup delay,
loss and retries, and when the base actually has the current checkpoint.
The existing payload sizes and laptop serialization times are measured.
The other inputs and the achieved simulated mission effects are
provisional. The manuscript, prior studies and models were preserved.

## Evidence and figures

The independent audit reconciled 10,007,478
events in 1,770 distinct logs and regenerated
all nine default policies for the first final seed byte for byte. All nine
unit tests passed. Across settings, 383 cases completed all
work and 1,687 missed the survey deadline. Unsuccessful
missions and failed uploads remain in the raw data.

- [Threshold versus distance](results/figures/01_threshold_vs_distance.pdf) · [Upload energy versus bandwidth](results/figures/02_upload_energy_vs_bandwidth.pdf)
- [Productive survey](results/figures/03_productive_survey.pdf) · [Completed workload](results/figures/04_mission_workload.pdf)
- [Landing energy and interventions](results/figures/05_landing_energy_and_interventions.pdf) · [Observation interruption](results/figures/06_observation_interruption.pdf)
- [Representative retirement trajectory](results/figures/07_representative_battery_trajectory.pdf)
- [Raw missions](results/raw/missions.csv) · [Landing energies](results/raw/landings.csv) · [Event logs](results/events/) · [Descriptive summary](results/summary.csv) · [Verification](results/verification.json)

All figures also have 600-DPI PNG exports. Figure labels K, N and F denote
KAHO payload, no transfer and full-model preservation. The 20, 25 and 30
labels denote the nominal fixed battery percentages.
