# Phase 2C results

Field-first reserve recruitment produced **24 natural multi-player opportunities in 6,203 review epochs**. Every opportunity involved multiple ready reserves. No two field helpers and no field-plus-reserve pair had concurrent feasible assignments. Iterative best response changed **zero** one-pass greedy decisions in the 160 held-out missions. The joint policy reduced deadline workload completion relative to the field-only game by **1.24 percentage points** in the default setting and **1.39 points** under strong heterogeneity.

## Opportunity audit

The archived Phase 2B game made 3,400 immediate field decisions in 320 missions. Across 3,080 consecutive within-mission gaps, the minimum was 0.00370 s and the median was 104.60 s. Fifty-five gaps were under 1 s and 1,335 were at most 60 s. There were no equal timestamps. The event loop committed or returned the field helper before the next event, so even near-concurrent arrivals remained separate. At an exactly shared timestamp the engine can still batch field helpers, as reproduced with Phase 2A control D. Phase 2C introduced no waits to change the timing.

| Joint game G, held-out review epochs | Count |
| --- | ---: |
| Total reviews | 6,203 |
| No candidate with a feasible assignment | 5,207 |
| One candidate with a feasible assignment | 972 |
| At least two candidates with feasible assignments | 24 |
| Multiple eligible field helpers | 0 |
| Field and reserve candidates together | 0 |
| Multiple admitted reserve candidates | 24 |
| Multi-player epochs with a shared target | 24 |
| Reviews with multiple positive post-field-trial deficits | 5,550 |
| Field destinations revised after reserve admission | 0 |
| G decisions different from F on the identical snapshot | 0 |

The mean was 0.166 eligible players per review. Multi-player decisions accounted for 0.39% of all reviews, 2.41% of reviews with at least one feasible player and 24 of 160 missions. There was one in every dense four-reserve mission and every six-grid mission. They were triggered by an actual first survey arrival, at 5.66 s in the dense setting and 36.22 s in the six-grid setting, and G dispatched multiple actual reserves at each. The two primary settings produced zero multi-player opportunities. The floor-zero sensitivity created one reserve-only opportunity per mission in all 12 limited-service runs.

## Game verification

All eight controlled cases converged. Their exhaustive verifier checked **12,046 feasible directed unilateral deviations**, with zero maximum identity residual. Runs took two to three complete sweeps and one to six accepted updates. G reached the enumerated catalogue optimum in five cases. The largest gap was 0.006646 normalized potential in the two-field, three-reserve case. G improved on F in two controlled cases, by 0.003289 and 0.000922 potential units, and tied it in six.

| Controlled case | Feasible profiles | G gap to H | Accepted updates | Sweeps |
| --- | ---: | ---: | ---: | ---: |
| 0 field, 2 reserves | 9 | 0 | 2 | 2 |
| 1 field, 1 reserve | 9 | 0 | 2 | 2 |
| 1 field, 2 reserves | 27 | 0.001157 | 3 | 2 |
| 2 field, 2 reserves | 81 | 0 | 5 | 3 |
| 2 field, 3 reserves | 243 | 0.006646 | 6 | 3 |
| 3 field, 3 reserves | 728 | 0.000016 | 6 | 2 |
| Covered workload | 3 | 0 | 1 | 2 |
| Deadline-limited reserve | 3 | 0 | 1 | 2 |

In the held-out G reviews, the solver recorded 7,472 deviation checks. Maximum identity residual and maximum terminal profitable deviation were both zero. There were at most three accepted updates and two sweeps. Exhaustive H reached the same potential as G in both sampled natural multi-player cases, which had eight and four feasible profiles. The median solver time for multi-player reviews was 120.3 ms. Median recruitment and field-trial time was 17.2 ms across all G reviews and 18.7 ms in multi-player reviews. These wall times were recorded during the parallel study and were excluded from the flight clock.

## Held-out mission performance

Entries are mean percentages of weighted work completed by the deadline. All policies in a row used the same seeds, geometry, fleet and battery-service configuration. The eight secondary settings used 12 seeds each. The default and strong heterogeneity settings used 32 each.

| Setting | A Static | B Field greedy | C Field game | D Joint nearest | E Joint max work | F Joint greedy | G Joint game |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 81.46 | 89.91 | 89.91 | 88.73 | 89.12 | 88.67 | 88.67 |
| Strong heterogeneity | 82.23 | 90.53 | 90.53 | 89.95 | 88.99 | 89.15 | 89.15 |
| Low uniform | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Mixed density | 84.01 | 91.79 | 91.79 | 90.76 | 90.45 | 90.68 | 90.68 |
| Clustered | 84.18 | 89.37 | 89.37 | 88.86 | 88.08 | 88.16 | 88.16 |
| Short, three active | 56.76 | 59.12 | 59.12 | 59.73 | 59.56 | 59.34 | 59.34 |
| No initial reserves | 67.12 | 74.92 | 74.92 | 75.12 | 75.02 | 74.92 | 74.92 |
| Dense, four reserves | 87.01 | 91.20 | 91.20 | 88.51 | 86.58 | 87.90 | 87.90 |
| Six grids | 94.51 | 99.80 | 99.80 | 99.16 | 97.03 | 98.01 | 98.01 |
| Limited service | 40.25 | 40.51 | 40.51 | 40.34 | 40.52 | 40.58 | 40.58 |

- **Joint recruitment versus field-only.** G lost 1.24 percentage points relative to C in the default setting (paired 95% CI −1.85 to −0.62) and 1.39 points under strong heterogeneity (−2.08 to −0.70). Intervals were also below zero in mixed density, clustered, dense four-reserve and six-grid settings. The dense setting lost 3.30 points (−4.25 to −2.28). On six grids, full completion fell from 10/12 to 3/12, a difference of −58.33 percentage points (−83.33 to −33.33). Low uniform and no initial reserve tied on deadline workload. The short and limited-service intervals included zero. The low-uniform missions all completed, with G averaging 152 s slower than C (−73 to 365 s), and 572 s faster than static A (453 to 673 s earlier).
- **Joint recruitment versus static.** G gained 7.21 points over A in the default setting (6.51 to 7.97) and 6.92 points under strong heterogeneity (6.13 to 7.70). The stronger field-only comparator C already provided larger gains in both settings. The joint game did not consistently outperform either joint nearest or joint maximum-workload selection across settings.
- **Iterative coordination.** G and F tied on all 160 missions. The primary equal-weight mean was 0.00 points with a paired 95% interval [0.00, 0.00] over the 64 primary missions. The 24 missions with actual multi-player opportunities also tied. Neither primary setting contributed to that subgroup. The opportunities in the observed subgroup were reserve-only, leaving the end-to-end value of mixed field-and-reserve iteration untested.

## Availability, energy and proximity

G made **184 proactive and 1,029 mandatory launches**. Field-only C made **1,204 mandatory launches**. G had **650 retirement-related shortage episodes**, compared with **576** for C. In **602** of G's episodes at least one aircraft was still away on a proactive sortie or its associated battery service. This co-occurrence alone cannot explain an individual shortage. The paired changes strengthen the availability finding at the policy level. G added 0.22 shortage episodes per default mission (0.09 to 0.38), 0.56 under strong heterogeneity (0.41 to 0.72), 1.00 in the dense four-reserve setting (1.00 to 1.00), and 1.17 in the six-grid setting (1.00 to 1.42).

G and C each recorded 652 battery-triggered retirements over the held-out set, with zero energy-guard failures in reconciled logs. The shortage increase therefore appeared alongside reduced access to replacements, without an increase in the aggregate retirement count. In the dense four-reserve setting G used 13.02 kJ more modeled energy per mission than C (4.97 to 21.40 kJ). For the limited-service sensitivity, removing the extra standby led to one more proactive launch and one fewer mandatory launch per mission. Workload completion fell a further 1.38 points (−1.75 to −0.98) with the same episode count. A count of episodes alone does not describe the amount of workload missed while reserves are unavailable.

The horizontal trajectory audit found 1,383 intervals below 10 m for G, with closest approach away from the base in 267. For C the corresponding counts were 1,395 and 189. These are operation-pair intervals. An encounter can span multiple legs. Ownership and energy feasibility do not establish safe physical separation.

## Operational assessment

The recruitment mechanism can create a game even when field completions are asynchronous. In this study it created competition among reserves. The finite-game identity, convergence and controlled instances justify the formulation as a coordination model. The evidence gives no mission-level advantage for iteration over one-pass marginal greedy. Under the tested short-slot and reserve-service constraints, early recruitment often used aircraft that the later replacement workload could have used. Field-only allocation remains the stronger operational reference for the tested settings.

The study used 20 development missions, 160 fresh held-out missions and a 12-mission floor sensitivity reusing the limited-service seeds. All eight automated tests passed. The final held-out batch took about 250 s and the floor sensitivity took 2 s, excluding report generation. The [summary](results/summary.csv), [paired intervals](results/raw/paired_intervals.csv), [decision rows](results/raw/evaluation_epochs.csv), [controlled checks](results/raw/control_equilibria.csv), [analysis counters](results/raw/analysis.json) and [test log](results/raw/tests.log) preserve the full metrics and negative outcomes.

[Potential by iteration](results/figures/01_potential_by_iteration.pdf) · [Workload by policy](results/figures/02_workload_by_policy.pdf) · [Multi-player opportunities](results/figures/03_multiplayer_opportunities.pdf) · [Game versus greedy](results/figures/04_game_vs_marginal_greedy.pdf) · [Recruitment and shortages](results/figures/05_recruitment_and_shortages.pdf) · [Equilibrium gaps](results/figures/06_equilibrium_gaps.pdf). Each figure also has a 600 DPI PNG.
