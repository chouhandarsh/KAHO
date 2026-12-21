# Phase 1 model audit

## Provisional operating assumptions

The default region is 1,000 m by 1,000 m, split into four 500 m grids.
The base is at Cartesian point (500, 500) m. The reference and execution
survey speeds are 5 m/s. Transit speed is 10 m/s. Effective strip width is
50 m. The nominal 30-minute battery at 150 W survey power gives 270,000 J
(75 Wh). The 20% energy reserve is 54,000 J (15 Wh). Transit uses 180 W.
The 60-minute deadline is measured from mission start to survey completion.
Default setup and upload are zero. The separate upload case uses 20 seconds
at 180 W once per sortie. These are synthetic parameters, including the
unmeasured turn time of 2 s per 90° and observation dwell of 5 s per follow-up.

Coordinates represent a level, unobstructed plane with a rectangular area of
interest. Widths are clipped for partial edge lanes. The model omits irregular
polygons, no-fly zones, collision avoidance, wind, acceleration, altitude
changes, launch separation and link contention. Simultaneous flights are
independent within the simulation constraints. All flights use a single sortie
with fixed initial assignments.

## Task generation and measurement

The fixed example puts buildings on lattices in four grids with 100, 600,
1,200 and 1,800 buildings/km², marking every fifth building for a follow-up.
The primary randomized design gives 30 reproducible seeds each for uniform
low (100/km²), medium (600/km²), high (1,800/km²), mixed, and clustered
environments. Counts are Poisson. The mixed environment assigns the four
density levels by grid. The clustered environment has a mean of 900/km²,
five seeded Gaussian centres, 65 m standard deviation, and a 20% uniform
component. Each randomized building is marked with an independent 0.20
follow-up probability.

The primary test treats the marked tasks and their locations as known to the
synthetic preflight planner. Each strip uses its marked task count divided by
its area for G2. This isolates route-model error. A separate G2 diagnostic
uses 0.20 times the building count as the expected number of tasks and keeps
the same marked tasks and executed routes.

The waypoint workload is the sum of the survey, transition, turn, observation
transit, and observation dwell durations of the full **single-block route** in
each grid. The observation takes place at the building's position. The UAV
departs and rejoins the strip at the cross-track projection. Each nonzero
detour includes 90°, 180°, and 90° stationary changes of heading. Consecutive
strips include a cross-track segment and two 90° turns. Area is credited only
to survey segments, at the assigned width. Each follow-up is credited once at
the end of its dwell. Base travel, setup, and upload are separate. Workload
completion uses area-equivalent G2 WU plus the WU of completed observations.

The executor integrates time and energy over separate waypoint legs. Turns
and observation dwell use survey power. Upload power includes the modeled
aircraft and communication costs during that interval. Safety energy is a
lower bound on remaining battery. The executor checks the survey deadline
and projected battery after each proposed leg, retaining enough for direct
recovery and any pending upload. If a leg fails, the vehicle returns from
the last safe point. An early return can abandon upload.

## Exact boundary and execution

Each UAV is assigned to one grid and one contiguous nonempty block of parallel
strips. Within a block the aircraft alternates scan direction and can choose
either lane order and either first entry edge. Each strip belongs to one
aircraft. Transit is straight between the base and the first or last waypoint.
A grid can receive multiple concurrent UAVs on disjoint strips.

For every contiguous interval, the catalog evaluates all four directions.
A dynamic program scans coverage from the first to last strip and considers
every feasible block. It tracks launched aircraft count and covered WU.
The full-cover minimum is the sum of the exact per-grid minima because each
aircraft serves a single grid and the grid constraints are independent.
We cross-checked every default grid by enumerating all subsets of the nine
gaps between its ten strips. For larger grids the dynamic program remains
exact for this route class, while brute-force checking is capped.

The global budget trials select complete, individually feasible blocks.
When a budget is too small they can omit strips. Their partial coverage is
maximized within complete feasible blocks. The G5 per-grid allocation is
also attempted directly. For any grid without a full feasible allocation at
that count, it makes a balanced contiguous assignment using original G2
weights and executes it until the first limit. Partially flown blocks can
contribute fractional coverage. The route-class minimum comes from the
exact search. Raw outputs distinguish planned constraint violations,
early returns, mission failures from unfinished work, and executed
battery violations.

## Operational overhead

The separate diagnostic adds four preflight components to G2. They are
whole-strip rounding, transition time, heading changes at transitions, and
additional transit and heading time to access marked observations. In default
geometry, whole-strip rounding is zero. Access time is separate from the
five-second dwell already included in original G2. All terms use prescribed
times and geometry.

The diagnostic matches full single-block time in these synthetic data because
it describes the same operations. Partitioning a grid removes some connector
legs, incurs different sortie endpoints, and must respect indivisible strips
and per-aircraft limits. Feeding corrected aggregate WU into G5 does not
resolve these effects. An operational estimator would need flight-based
calibration and route-level verification.
