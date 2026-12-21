# Game formulation audit

The implementation follows Section IV-D of the local `C:/Users/darsh/Downloads/KAHO (17).pdf`, SHA-256 `2e65850aa334d323ac0535caf6ac192cb4a7b20ac35b3c31e53dba8321ea8468`. Pages 6 and 9–12 cover (G9a), field eligibility, Equations (56)–(73), Theorem 1 and Algorithm 1. The Phase 2A integration verifies the archived source hashes in its [verification record](../kaho_multihelper_v1/results/raw/verification.json).

| Manuscript | Implementation |
| --- | --- |
| (20a), (30), (64) | The guarded execution engine advances or retires each UAV first. A field UAV can enter the batch after its assignment is complete and it can safely return. A still unfinished original grid is eligible alongside external grids. Existing inbound assignments remain in the forecast. |
| (56)–(58) | `KnowledgeTerm` represents distinct workload times the incremental mode score relative to the UAV's own score. `Weights.potential` retains the knowledge contribution. Phase 2B uses own mode, with zero incremental compatibility and weight γ = 0. |
| (59) | From the predicted observation times, sum the weighted time between each observation and the common deadline. The difference of these sums is the exact integral of the difference in the two right-continuous remaining-work step functions. |
| (60)–(62) | α and β are 0.5. One positive reference is the initial mission workload. Every candidate uses the same horizon and reference at a given epoch. With one helper, a strictly positive best response selects its destination. A tie keeps the current action. |
| (63)–(66) | Players are simultaneous uncommitted field UAVs. The zero action is safe return in the immediate design. In the separate periodic sensitivity, a UAV can remain available through a predecision hold if the predictive guard permits it. A positive action identifies the destination with own-model operation. |
| (67) | Destination actions induce a deterministic schedule across every unfinished grid. A matching selects distinct cell segments and the engine forecasts protected, incumbent, inbound and helper legs. The differences in deadline work and progress are evaluated against the same no-additional-help schedule. Negative effects from reconnected incumbent routes enter the potential with their sign. |
| (68)–(73) | Utility subtracts the common unilateral-withdrawal potential. Sequential best response recomputes the joint schedule on each tested action and accepts only changes above the frozen numerical tolerance. A final sweep audits stability before commit. |
| (G9a) | A grid forecast reports max(0, outstanding WU minus distinct predicted WU by the deadline). Credited inbound capacity starts with its predicted arrival. Executed observations alone reduce the live ledger. |
| Algorithm 1 | Each event advances safety and work first. A field-only decision epoch forecasts immutable route inputs, then commits selected reservations once. Existing Phase 2A residual replacement after retirement and finite battery servicing remain in the event loop. |

## Schedule and feasible actions

A destination has up to ten disjoint slots made from contiguous unstarted route blocks. The slot size grows with the candidate pool and is at least two blocks where available. A final fragment or a short run can form a smaller slot. Each incumbent's protected block and active operation stay in its existing plan. Existing inbound UAVs stay committed. A slot is an edge for a helper only when the aircraft can reach it, finish its assigned observations by the deadline, and return with the landing reserve after every operation.

For a selected subset of helpers, the solver matches all of them to distinct slots. For each possible slot subset, a bitmask dynamic program finds the best helper assignment, then recomputes the incumbent forecast through the remaining queue, including extra connectors. Pending blocks are tentatively appended when an incumbent can service them in time. The assignment within a slot mask affects helper contribution independently. The removed slots fully determine the incumbent forecast for that mask. This separation is valid here because own-model operation has no donor interruptions or common communications bottleneck.

If a feasible profile loses one helper, its remaining slot assignments are still legal. The solver recomputes the best such assignment after the released slot returns to the incumbent or pending pool. This supplies a feasible withdrawal for Theorem 1 within the catalog. All operational policies use this same catalog, routes and feasibility test. Exhaustive B7 optimizes over the induced destination profiles and their slot schedules. The catalog restricts which work can be transferred, so its optimum is conditional on that action set.

The immediate design returns idle UAVs unless a field action is selected. The periodic design charges the archived waiting power for an airborne hold up to the next 60 s boundary and tests the return budget before holding. No ground reserve becomes a game player. Base-side replacements use the existing Phase 2A residual dispatcher after retirement. A forecast includes the current task map, committed routes, available energy and deadline. It excludes future reserve admissions, future decisions and future realized disturbances.

## Comparator decisions

| Policy | Destination selection for the current batch |
| --- | --- |
| B1 Static | Return every eligible field UAV. Mandatory reserve replacement continues. |
| B2 Random feasible | At each UAV's turn, draw uniformly across keeping it at return and all feasible destinations in the current tentative profile. This baseline screens feasibility independently of utility. |
| B3 Nearest feasible | Among feasible destinations with positive marginal potential, choose the shortest distance to the proposed first cell. |
| B4 Maximum remaining workload | Among feasible destinations with positive marginal potential, choose the largest outstanding grid workload. |
| B5 Sequential marginal greedy | Visit players once and choose the greatest positive marginal potential. Subsequent trials can rematch cells while the earlier players' destinations stay fixed. |
| B6 Potential game | Use B5's marginal objective and continue revisiting players until no profitable unilateral move remains. |
| B7 Exhaustive joint optimization | Enumerate every feasible destination profile in the controlled cases and choose the maximum potential. |
