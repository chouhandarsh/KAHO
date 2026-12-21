# Phase 2B results

The potential game improved on one-pass marginal greedy in three controlled cases. On the 320 held-out missions, the immediate policies produced identical B5 and B6 trajectories because every decision had one helper. Field assistance itself improved workload completion over static allocation in five settings. The periodic sensitivity created two multi-helper opportunities and reduced mean deadline workload completion.

## Potential identity and convergence

The potential identity held for all **108,396 feasible directed unilateral deviations** checked by independent enumeration across nine controlled cases. The maximum absolute residual in these controls was **0** in double precision. Best response terminated at an enumerated equilibrium in every case after **one to three complete sweeps** and **zero to eight accepted updates**. The terminating no-change sweep is included. No accepted profile repeated, and all unilateral withdrawals were feasible.

| Helpers | Feasible profiles | Equilibria | Accepted updates | Sweeps | B6 potential | Gap to B7 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 1 | 1 | 2 | 0.086921 | 0 |
| 2 | 9 | 1 | 2 | 2 | 0.154441 | 0 |
| 3 | 27 | 3 | 4 | 3 | 0.232092 | 0.001990 |
| 4 | 81 | 6 | 4 | 2 | 0.301763 | 0.002684 |
| 6 | 727 | 2 | 7 | 3 | 0.418027 | 0 |
| 8 | 6,303 | 70 | 8 | 2 | 0.487930 | 0.002233 |

B6 reached the enumerated optimum in six of nine controls. Its largest absolute gap was 0.002684 normalized potential, about 0.88% of the corresponding B7 value. It improved on sequential marginal greedy in three controls and tied in six. In the two-helper control, one helper added 52 WU by the deadline. Adding the second on the same grid increased the combined gain to 92 WU, so its marginal contribution fell from 52 WU alone to 40 WU with the first helper already assigned. The deadline-limited control stayed at the all-return profile, and the aircraft with insufficient energy was excluded from survey actions in the energy-limited control.

The eight-helper cold runs took about 49 ms for B6 and 1.35 s for B7 on the study computer. These times cover software evaluation of a single frozen control. The slot catalog bounds the optimization problem, and computation time is separate from modeled flight and the explicitly charged periodic holds.

## Held-out missions

The table reports mean percentage of weighted workload completed by the deadline. The six operational strategies share the same initial fleet and operating conditions on each seed. B7 was evaluated only on the controlled decision instances.

| Setting | Independent missions | B1 static | B2 random | B3 nearest | B4 max workload | B5 marginal greedy | B6 potential game |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 100 | 81.24 | 86.85 | 89.22 | 89.85 | 89.75 | 89.75 |
| Strong heterogeneity | 100 | 82.25 | 87.25 | 89.69 | 90.20 | 90.20 | 90.20 |
| Low uniform, 120 min | 30 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Mixed density | 30 | 84.33 | 88.85 | 91.52 | 91.99 | 91.96 | 91.96 |
| Clustered | 30 | 84.07 | 87.54 | 89.79 | 90.06 | 90.26 | 90.26 |
| Three active, 60 min | 30 | 55.15 | 57.72 | 58.63 | 58.90 | 58.90 | 58.90 |

- **Static allocation.** B6 improved workload completion by **8.51 percentage points** in the default setting (paired 95% CI 8.16 to 8.84) and by **7.95 points** with strong heterogeneity (7.56 to 8.34). The other constrained settings gained 3.75 to 7.63 points, with intervals above zero. All policies completed every low-uniform mission. B6 saved 774 seconds versus static there (669 to 883 seconds earlier). B6 had zero complete missions in the five constrained settings.
- **Random and conventional greedy.** B6 improved over random feasible selection in the five constrained settings, with paired mean gains from 1.18 to 3.10 points and intervals above zero. Against nearest feasible, B6 gained 0.52 points on the default missions (0.28 to 0.76) and 0.51 points under strong heterogeneity (0.16 to 0.85). The remaining nearest-feasible intervals included zero. Every comparison with maximum-remaining-workload greedy included zero. Its unrounded mean was slightly higher than B6 in the default, strong-heterogeneity and mixed-density settings.
- **Iterative coordination.** B6 and B5 tied on all 320 immediate held-out missions. The equal-weight primary estimate was **0.00 points** with a paired 95% interval of **[0.00, 0.00]** across the 200 primary missions. This is an observed tie under a decision process with no natural multi-helper epochs. It supplies no estimate of the advantage when simultaneous competition is common. B6 completed 3,400 natural decision epochs, all with one eligible helper. At those epochs the maximum identity residual and the maximum profitable deviation after termination were both 0. There were at most two sweeps and one accepted update per epoch. The median solve time was 26.0 ms.

In the default setting, B6 increased productive utilization by 2.63 percentage points (2.51 to 2.75) over static allocation. It also used 275.44 kJ more modeled flight energy (264.81 to 284.89) and flew 8.78 km farther across the fleet (8.42 to 9.09). Both policies averaged eight reserve launches. These costs accompany the extra coverage and include recovery flights.

## Periodic coordination sensitivity

The 60 s polling policy produced **2 multi-helper epochs in 114 opportunities** (1.75%) across the 30 paired heterogeneous missions. B6 and B5 chose return for both aircraft in each of those epochs. The same-snapshot potential differences were zero, and all 30 periodic B6–B5 mission comparisons tied. Compared with immediate B6 on those same seeds, periodic B6 completed **0.34 percentage points less work** (paired 95% CI −0.52 to −0.18) with a mean of **82.5 aggregate UAV-seconds of holding** per mission. The mean total-energy difference was +0.99 kJ (−3.27 to +4.21 kJ). The tested batching rule created simultaneous availability and its net operational effect on deadline workload was negative.

## Trajectory audit

| Immediate policy | Operation-pair intervals under 10 m | Closest approach away from base |
| --- | ---: | ---: |
| B1 Static | 2,407 | 257 |
| B2 Random | 2,450 | 300 |
| B3 Nearest | 2,535 | 385 |
| B4 Maximum workload | 2,474 | 324 |
| B5 Marginal greedy | 2,480 | 330 |
| B6 Potential game | 2,480 | 330 |

The counts are two-dimensional overlap intervals across the 320 held-out missions per policy. Consecutive positive-duration leg pairs can describe the same encounter. The archived Phase 2A controlled experiment reported 13 away-from-base intervals and used the same distance screen. This chapter validates task ownership and each aircraft's return-energy guard. Operational use would also require trajectory deconfliction and flight evidence.

## Assessment

The exact-potential identity and convergence hold for the implemented frozen game. Exhaustive controls show when unilateral iterations improve the allocation and when a locally stable profile falls short of the catalog optimum. The held-out evidence supports direct field assistance relative to static allocation and gives some gains over nearest-feasible selection. It does not establish an end-to-end benefit from iterative coordination over one-pass marginal greedy under the observed opportunity mix. The separate periodic comparison demonstrates a workload cost of deliberately pooling decisions at the tested interval.

All 12 tests passed. The experiment executed 180 development missions, 320 held-out missions and 30 paired periodic sensitivity missions drawn from the held-out heterogeneous setting. The three mission batches took approximately 17 minutes in total. The [test log](results/raw/tests.log), [run metadata](results/raw/analysis.json), [raw mission rows](results/raw/scored_missions.csv), [summary](results/summary.csv), [equilibria](results/equilibria.csv), [convergence](results/convergence.csv) and [paired statistics](results/raw/paired_statistics.csv) contain the auditable evidence.

[Potential by iteration](results/figures/01_potential_iterations.pdf) · [Workload completion by policy](results/figures/02_workload_completion.pdf) · [Optimality gap](results/figures/03_optimality_gap.pdf) · [Solver runtime](results/figures/04_solver_runtime.pdf) · [Remaining workload](results/figures/05_remaining_workload.pdf) · [Representative reallocation](results/figures/06_geographical_reallocation.pdf). Each plot is also available as a 600 DPI PNG.
