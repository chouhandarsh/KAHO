# Simulator validation

## Analytical timeline

Control B uses a 100 m × 300 m rectangle, one scan strip, and camera
centers at northings 50, 150 and 250 m. Base is at northing zero. Travel
is at 10 m/s and scan movement at 5 m/s. Both modes use 100 W. The
80-second nominal endurance gives 8,000 J, of which 1,600 J is reserved.
Each sortie can spend 6,400 J. There are two physical UAVs, one survey
position, one charger with 30 seconds of service, and a 180-second
survey deadline. No timed event forces a replacement.

| Event | Analytical time | Executed |
|---|---:|---:|
| UAV 1's first exposure after 50 m outbound | 5 s | 5 s |
| UAV 1's second exposure after 100 m scan, then retirement | 25 s | 25 s |
| UAV 1 reaches base after 150 m return | 40 s | 40 s |
| UAV 2 reaches the saved cursor after 150 m travel | 40 s | 40 s |
| UAV 2 completes the final exposure after 100 m scan | 60 s | 60 s |
| UAV 2 reaches base after 250 m return | 85 s | 85 s |

UAV 1 would need 7,000 J to finish all three cells and return. It
instead spends 4,000 J on the first two. A fresh UAV can finish the last
cell from the saved cursor and return on 6,000 J. Work is complete at
60 s, the interruption from retirement to first successor observation
is 35 s and flight energy is 10,000 J. The executed pack and work
ledgers agree. [Control B event log](results/events/control_B.jsonl.gz)

Control D removes the second physical UAV. The first aircraft lands
at 40 s, occupies its charger until 70 s, redeploys under the same
identity, and completes at 105 s. Control E produces simultaneous
retirements with one waiting request. Control C censors the interruption
at the deadline during an unavailable replacement. Control F blocks
the unsafe outbound dispatch. Controls A and G produce zero replacement
requests. [All controlled mission rows](results/raw/controls.csv)

## Automated and artifact checks

The [16 unit tests](tests/test_simulator.py) cover all seven controls,
exact-deadline completion, mutually exclusive operations, pack
conservation, finite swaps and chargers, turnaround duration, no
unlimited charged stock, footprint union at clipped edges, work
conservation, route continuation, identity, an unreachable workload,
and seeded reproducibility. No time-step convergence study is needed
for this event-driven implementation.

The [independent verifier](src/verify.py) streams the saved logs and
reconstructs flight operation intervals, pack energy/location usage,
swap and charge durations, task uniqueness, deadline and reserve
constraints, and totals against the raw mission CSV. It reruns seed 0
for every pilot setting and verifies the compressed logs byte for byte.
The completed checks reconciled 2,548,994 events across 487 streams and
matched all 16 seed-zero pilot logs.
The run verifies the original Phase 1 hashes before writing new data.
[Verification record](results/verification.json) · [Unit test log](results/tests.log)

The checks establish scheduler and accounting behavior for the declared
operations. Real flight coverage, battery servicing duration, route
feasibility under wind or obstacles, and collision-free concurrent
execution require separate data and validation.
