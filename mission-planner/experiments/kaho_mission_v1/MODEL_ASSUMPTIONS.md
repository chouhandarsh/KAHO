# Model assumptions and measurement conventions

## Geometry, aircraft and work

The default survey covers 2,000 m × 2,000 m with a base at (1,000, 1,000) m.
The layout has two columns and two rows of operational grids. A 100 m ×
100 m axis-aligned reference footprint with 20% overlap in both directions
gives 80 m camera-center spacing. Each grid is subdivided into disjoint
responsibility cells of at most 80 m × 80 m, clipped at the edges. The actual
camera rectangle can overlap adjacent cells or cross grid boundaries. We
independently calculate the union of the rectangles clipped to the region.
Only the owner cell is credited on each capture at its center.

Each grid has one survey position. The initial active count caps concurrent
holders of these positions. Each physical UAV can hold one position. Each
departure gives that UAV a new sortie number. Initial reserve count is the
physical fleet minus the configured active count. The dispatcher can use any
aircraft currently ready at base. It prioritizes request timestamp and grid
ID, then aircraft availability timestamp and UAV ID. Simultaneous events are
processed before dispatch.

Uniform or mixed building counts are Poisson per grid. Clustered maps draw a
regional Poisson count and use a mixture of uniform and bounded Gaussian
samples. An independent Bernoulli draw marks each building for follow-up.
The same seed is reused across matched hardware settings. Different seeds
generate independent draws within each setting. Buildings are inventory
points. The experiment has no image inference or building accuracy metric.

Each route follows a deterministic serpentine of camera centers. Consecutive
strips have a cross-track movement and two yaw operations. A marked follow-up
is visited after capture of its owner cell. It models approach and return to
the line, yaw, and a five-second stationary supplemental observation at the
marked building. Turn times are a two-second increment per 90° with fixed
observation maneuvers. Connecting travel, turning, dwell and scanning are
mutually exclusive operations. The last observation finishes the assignment
and direct return can omit an otherwise redundant trailing connector.

Task WU are equivalent reference survey seconds. A coverage cell's WU is
its area divided by survey speed times effective cross-track spacing.
A follow-up's WU is its nominal inspection dwell. Traversal, yaw and wait
affect feasibility and elapsed time. Only confirmed observations earn task
credit. A completed operation advances a persistent route cursor. The
successor flies to the next operation's start, then continues at that cursor.
It can cross already surveyed areas in transit without repeating work.

## Time, energy and physical resources

The event simulator advances to operation completions, readiness, servicing
and the survey deadline. There is no numerical time step. An observation
finishing exactly at the deadline is accepted. A waypoint operation that
would finish later is refused and incomplete work remains in the ledger.
Recovery may finish after the deadline. Subsequent finite ground servicing
events remain in the log, including any queues with no enabling resource.

Travel and survey speeds are 10 and 5 m/s. The default 30-minute endurance
at 150 W survey power gives 270,000 J (75 Wh). Minimum landing energy is
54,000 J (15 Wh). Each operation costs its configured power times duration.
Before it starts, the controller checks its cost plus a direct return from
its endpoint and the landing reserve. Travel uses 180 W. Hover, turns and
airborne waiting use 150 W. Optional status telemetry uses an inclusive
160 W during the report. Default status and entry waits are zero. Grounded
waiting uses no pack power. Charge energy enters the pack ledger at service
completion. Ground station electrical efficiency is outside flight energy.

Default service has two swap bays, two chargers and two full spare packs
in addition to the six installed packs. A swap needs both a bay and a free
charged pack. At swap completion the removed pack joins the FIFO charger
queue. Direct charge occupies a charger with the installed pack. Both
nominal durations are ten minutes in the default YAML. Optional ground
turnaround is zero by default. Queueing is computed from resource
availability. Fixed charge intervals produce full packs upon completion.
Sorties, pack locations, and aircraft readiness have separate ledgers.

## Assessment boundary

The plane omits obstacles, altitude changes, acceleration, wind, collision
avoidance, launch-pad contention and GPS error. The footprint is fixed in
world coordinates. Return checks use operation endpoints and constant power
between them. These assumptions do not establish a physical safety envelope.
Retirement occurs at a boundary when a proposed next operation would violate
the recovery constraint. The outgoing UAV returns immediately and a pending
request does not hold it in flight. The service gap is retirement to the first
confirmed successor observation. It is censored at the deadline if unresolved.
Concurrent gaps sum in grid-seconds. Each replacement request can count one
shortage when the FIFO dispatcher lacks a ready aircraft. A blocked energy
or deadline screen is a separate event.

Flight-based calibration is required for the camera footprint at altitude,
usable image overlap, turning and inspection durations, power by flight mode,
usable battery capacity under load, wind and recovery costs, separation and
concurrent launch constraints, charger duration and taper, spare inventory,
swap time and electrical losses. Fleet minimality and KAHO policy effects
require separate studies.
