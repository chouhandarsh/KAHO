# Retirement policy audit

The reviewed manuscript is the latest local export, `KAHO (17).pdf`
(20 December 2026, SHA-256
`2e65850aa334d323ac0535caf6ac192cb4a7b20ac35b3c31e53dba8321ea8468`).
Equations (18)–(21), including (20a), appear on PDF page 6.
The Phase 0 reference was read from its
[model assumptions](../kaho_mission_v1/MODEL_ASSUMPTIONS.md),
[results](../kaho_mission_v1/RESULTS.md),
[validation](../kaho_mission_v1/SIMULATOR_VALIDATION.md),
[battery guard](../kaho_mission_v1/src/battery.py), and
[mission engine](../kaho_mission_v1/src/mission.py).

## Existing predictive control

For aircraft energy $E$, a proposed operation of duration $\Delta t$ and
power $P$, and the resulting position $x'$, Phase 0 executes only when

$$E-P\Delta t \ge E_{\rm safe}+
P_{\rm travel}\lVert x'-x_{\rm BS}\rVert/v_{\rm travel}-10^{-8}\text{ J}.$$

The check is at each operation boundary. A separate guard stops work that
would finish after the survey deadline. Failure of the energy check causes
retirement and direct return from the aircraft's **current** position.
The existence of a successor plays no role in that decision. Phase 0
already implemented the return-and-reserve part of (20) and a predictive
version of (20a) for zero knowledge cost. The small equality tolerance
lets Phase 0 execute operations whose projected energy exactly equals the
return-and-landing requirement. Dynamic-NoKT uses the original engine
and its exact boundary behavior.

## Implemented comparisons

| Label | Threshold | Knowledge preservation |
|---|---|---|
| A · Fixed-20-KAHO | 20% at the present operation boundary | 137,825-byte payload |
| B · Fixed-25-KAHO | 25% | Same payload and link requirements as F |
| C · Fixed-30-KAHO | 30% | Same payload and link requirements as F |
| D · Dynamic-NoKT | Original Phase 0 predictive guard | None |
| E · Dynamic-FullModel | Predictive Eq. (20a) with (19) | 44,872,481-byte state |
| F · Dynamic-KAHO | Predictive Eq. (20a) with (19) | 137,825-byte payload |
| Fixed-20/25/30-NoKT | Same fixed triggers as A/B/C | None |

For each fixed policy, an operation is blocked when the mandatory guard
requires it even if its present battery percentage remains above the fixed
cutoff. Those blocks are recorded as **safety interventions**. In the
operational comparison all policies keep mandatory recovery checks
enabled. Consequently, a fixed threshold that would have been unsafe is
observed only through an override, never through an unsafe flight.

The preservation guard adds the current or predicted checkpoint's resource
cost to the reserve. At the current boundary it checks (20a) at the planned
return departure point. For the next operation it checks energy after the
operation against its endpoint's return cost, reserve, and prospective
preservation budget. The physical guard remains independently enforced.
Normal completion and a stop caused by the deadline release the aircraft
without optional upload. Threshold (21) is reported as a battery
percentage, not clipped to 100%; an infeasible budget can exceed capacity.

Version matching, serialization, stationary transmission, acknowledgment
and fallback are the additions tested here. A failed partial upload never
makes the version available at base. The existing FIFO dispatcher and
aircraft servicing rules continue while the retired aircraft uploads and
returns. The successor receives no detector update or work-rate benefit.
