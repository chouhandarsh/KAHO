# Simulator validation

## Independent checks

[evidence.py](src/evidence.py) reconstructs the observation ledger from the emitted events. It checks legal transitions, owner continuity, operation start and end causality, energy arithmetic, the remaining return allowance, observed coordinates and duration, deadline adherence and exactly one credit per task. It sweeps actual footprint rectangles independently of responsibility cell bookkeeping. Completed runs must cover the full region. The engine also reconciles installed and uninstalled batteries across flight, swaps and charging.

For overlapping positive-duration pairs of modeled legs, the separation audit evaluates the minimum horizontal distance in continuous time. Let relative position be \(r(u)=r_0+u(r_1-r_0)\) on the common interval, with \(0\le u\le1\). Squared separation is minimized at \(u=\mathrm{clip}_{[0,1]}[-r_0\cdot(r_1-r_0)/\|r_1-r_0\|^2]\), using the initial point for a constant relative position. The audit flags intervals below 10 m and records whether their closest approach is at the common base. Counts are overlapping operation pairs. An encounter can span several pairs. Isolated instants without a positive-duration overlap, altitude, launch spacing and real-world collision risk are outside this audit.

## Controls and hand calculation

In A the first capture is 50 m from base, so entry at 10 m/s takes 5 s. Scanning the 100 m gap at 5 m/s takes 20 s, and the second capture is at 25 s. The 150 m return takes 15 s, giving landing at 40 s. With 100 W throughout flight, the aircraft consumes 4,000 J. The test compares this result and the operation trace to the native Phase 0 implementation.

Scenario E uses one 65 s dwell to keep the partially charged aircraft in its first cell while its peers start scanning. Its predictive guard allows the dwell and rejects the following scan at 70 s. That cutoff falls in both peers' positive-duration scan legs and follows from the task and battery settings.

The automated suite independently exercises A–J and adds illegal-transition rejection, finite charging and same-airframe reuse, replacement during an unfinished follow-up, deadline-boundary capture and infeasible dispatch, a 2D crossing between distinct task assignments, and exact repeated logs for a fixed seed. The [test log](results/raw/tests.log) records the executed tests. Each [case manifest](results/raw/) includes the geometry, task IDs, parameters, and any partial battery or priority control inputs. Prior Phase 0 and Phase 1 sample identities, physics, and archived metric definitions are checked with the [legacy replay table](results/raw/legacy_replay.csv).

## Regression modes

When the concurrent extension is disabled, the wrapper calls the integrity-checked legacy engine. Phase 0 replays include all seven archived controls, all 30 default missions, and seed zero from every other pilot setting. Phase 1 replays include all nine archived default policy configurations at seed 31000 and Dynamic-NoKT at the remaining 29 default seeds. Each replay regenerates and compares the complete metrics and the compressed event log SHA-256. Phase 1 archival transfer settings are exercised only in that legacy replay path. The Phase 2A Scenario A test compares the new engine directly to the old engine. New-mode ablations use the same concurrent engine with field assistance disabled and remain separate from archive reproduction.
