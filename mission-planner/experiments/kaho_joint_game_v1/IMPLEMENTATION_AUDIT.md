# Phase 2C implementation audit

The latest local manuscript is `C:/Users/darsh/Downloads/KAHO (18).pdf`, SHA-256 `b314e260323a47562dd4d49c920d09c84a508ad93d359fb273b16d55a096463a`. The implementation follows the local text on pp. 6 and 9–12 for (G9a), (20a), (30), (56)–(73) and Algorithm 1. The source imports and reports use the frozen Phase 2B code and checksums, plus the archived Phase 2A battery, servicing, geometry and motion model.

## Phase 2B behavior

The immediate field-only loop collects aircraft that finish assigned work in the same event-time batch. It evaluates the available batch and sends each aircraft on its new route or back to base before advancing the clock. A helper available at an earlier event therefore cannot wait in the uncommitted field pool for a later one. A same-time completion still allows a multi-field decision. The Phase 2A control D reproduces this in a new test with the immediate clock and no artificial hold. The [archive audit](results/raw/phase2b_audit.json) counts observed gaps between Phase 2B's immediate opportunities, and comparisons A–C invoke the unmodified Phase 2B implementation.

In Algorithm 1, Phase 2B performed Steps 7–9 for field aircraft, then committed the field-only result. It left reserve admission after a tentative field plan, joint reevaluation and precommit residual reassessment outside the game. Its separate mandatory dispatcher assigned replacements following an energy-driven retirement. Cached or waiting checkpoint modes, knowledge transfer, donor interruptions, checkpoint preservation and detection output were outside that experiment and remain outside Phase 2C's own-model evaluation.

## Phase 2C decision sequence

| Manuscript step | Implemented behavior |
| --- | --- |
| (20a), (30), Steps 5–7 | Apply battery guards at operation boundaries and retire independently of the game. A field helper has completed its current assignment, has no commitment, and retains enough energy for return. Candidate grids include the original grid when work remains. |
| Steps 8–9 | Freeze current flights, protection of active blocks, pending tasks, workloads, time, battery and physical readiness. Solve the field-only game in that snapshot. Zero field players give the incumbent-only baseline. |
| (G9a), Steps 10–12 | Compute remaining known workload minus distinct work forecast by the deadline under the field trial, clipped at zero. Committed inbound crews contribute only after modeled arrival. Screen real, service-complete base aircraft and their outbound route, individual cell work, travel, return reserve and deadline. Only positive-deficit grids open reserve edges in this trial. Readiness uses own-model operation. |
| (56)–(69), Step 13 | Reevaluate field and reserve assignments on the same frozen catalogue, no-helper baseline and horizon. The matching can change a tentative field destination or leave it unassigned. A reserve's zero action leaves it at the base without a new sortie. |
| Steps 15–18 | Recompute distinct reservations and remaining demand on the selected profile. Verify live ownership, the still-ready reserve population and absence of duplicate task assignments. Commit the final profile once. Since simulated time does not advance during evaluation, trial planning cannot consume time or energy before commitment. |
| Steps 19–23 | Continue finite servicing and the legacy dispatcher for pending retirement replacements. Record shortage episodes, proactive sorties and verified work. Advance to the next actual event. |

Reviews occur at opening, field completion, arrival into survey, battery retirement and completion of servicing. At arrival, unstarted blocks can enter the donor catalogue while the current block stays protected. No field helper waits in order to enlarge the player set. The incremental prefix forecaster avoids repeating flight prefixes while preserving the Phase 2B deadline, guard, block timing and ownership checks. A parity test compares forecasts and field profiles against the original implementation.

## Reserve retention

The reserve pool contains physical UAVs at the base in an available or redeployment-ready state with a pack above the landing reserve. Charging, swapping, returning and committed aircraft remain outside the pool. The pool can include an aircraft originally assigned to active surveying after it returns and completes service. An initial reserve count of zero still permits this recycling.

For pending retirement requests with a positive incumbent-only residual, the retention rule scans requests in chronological order and protects the first remaining aircraft that can execute the first block of an available contiguous sequence. The primary policy keeps one additional ready aircraft if the currently committed routes forecast another energy-triggered stop before the deadline and a ready aircraft remains. This standby forecast uses current flight plans. It makes no promise about future retirements after further reallocations. A floor-zero sensitivity removes this extra standby while preserving priority for existing retirement requests. The same mandatory dispatcher runs after commitment for all policies. A shortage can reflect lack of a ready aircraft or lack of a ready aircraft that can fly the pending work within its window.

| Policy | Allocation |
| --- | --- |
| A | Static field assignments plus mandatory replacements |
| B | Original field-only sequential marginal greedy |
| C | Original field-only potential game |
| D | Joint nearest feasible among positive marginal offers |
| E | Joint largest remaining workload among positive marginal offers |
| F | Joint sequential marginal greedy |
| G | Joint iterative best response |
| H | Exhaustive destination profiles on the controlled and sampled tractable joint snapshots |

D–G use the same field-only trial, reserve rule and frozen task catalogue. F and G start from the same all-zero profile, order field players first and reserve players second, and use the same positive marginal criterion. F executes one sweep. G can revise those choices. Same-snapshot comparisons inspect both choices regardless of how the two policies' actual trajectories subsequently diverge.
