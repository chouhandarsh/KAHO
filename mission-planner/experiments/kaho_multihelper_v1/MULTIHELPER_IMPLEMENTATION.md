# Multi-helper implementation

## Work and movement

Each grid holds zero or more live assignments. Each assignment consists of one protected cell block and a queue of future blocks in serpentine order. A cell block can contain its camera capture and one or more follow-up observations. A retired UAV can release a partially finished block. The next route includes its remaining observations with no repeated coverage credit. The controller keeps the protected block intact during ordinary reallocation, including an approach or an observation already underway. This is a conservative restriction on the candidate set.

The observation ledger permits the following transitions.

```text
PENDING → RESERVED → IN_PROGRESS → COMPLETED
             ↓
           PENDING
```

`RESERVED` and `IN_PROGRESS` each have one physical owner. The reservation transaction verifies the entire set before making a change. At each assignment or work-credit update, the controller verifies grid membership, ownership, unique task IDs and conservation of original workload. The vehicle's route cursor advances at actual operation ends, including zero-duration captures. A helper can collect observations only after physically completing its travel to the target route.

The local planner uses Phase 0 waypoint primitives for straight scan legs, strip crossings, yaw holds and follow-up detours with dwell. A direct field transit starts from the helper's actual position and retains its physical identity, sortie and battery. Takeoff travel, service and any retirement return consume time. Each progression evaluates the same energy guard as Phase 0.

\[
E_{\text{current}}-P_{\text{op}}\Delta t\ \ge\ E_{\text{safe}} + P_{\text{travel}}\|x_{\text{end}}-x_{\text{base}}\|/v_{\text{travel}}.
\]

The engine uses metres, seconds, watts and joules. The energy ledger books a whole operation at completion. The forecaster handles a live operation using its scheduled end and full unbooked energy. Coverage weights retain the Phase 0 convention of cell area divided by survey speed and cross-track strip spacing, plus follow-up dwell weights. A workload unit (WU) has this reference-time definition. It is distinct from elapsed flight time on a route with turns, detours and repositioning.

## Deterministic allocation

1. After a grid is complete, a field UAV can attempt one reallocation at that event time. Controlled directives can specify a target and the first requested cell. The integration policy evaluates unfinished grids and selects the nearest beneficial feasible offer after choosing the best forecast within each grid.
2. A candidate takes a contiguous prefix of pending work or a contiguous suffix of an incumbent's unstarted queue. The forecast simulates every proposed flight leg with the existing survey deadlines and energy guard, plus the current operation and protected cell block. An option must increase distinct WU forecast by the deadline or advance the last predicted observation for the same WU. Every task assigned to the candidate must fit its forecast budget. Equal forecasts use deterministic travel and ID ordering.
3. Reservations are updated immediately in physical-ID order for simultaneous requests. The second request sees the updated plan. An inbound helper's reserved segment is protected from ordinary reallocation until arrival. The controlled priority update can revoke unstarted reservations while the aircraft is in transit. The aircraft finishes the booked transit, checks the cancellation at arrival and returns safely.
4. A battery retirement immediately releases that aircraft's unstarted work and schedules a safe return. The controller projects a continuation for remaining incumbents first, greedily appending feasible pending blocks. Only pending residual work can trigger a base-side replacement. Ready aircraft are ordered by availability time and physical ID. The original finite-resource charging and swap implementation handles landing and service.

At each timestamp, already-booked operation completions are applied before helper and reserve decisions. Immediate captures are drained at that same clock value. A task ending exactly at the deadline counts. Unfinished deadline work remains visible and recovery or ground servicing can continue. With continuous time, equal timestamps in the controls are exactly representable arithmetic cut points rather than a timestep convention.

## Scope of the model

The forecaster is a deterministic heuristic over the existing cell segmentation, protected blocks, FIFO service and greedy residual assignments. It evaluates individual flight routes and can leave work unserved even where a different feasible allocation exists. A base aircraft handles one queued contiguous pending run per dispatch. Field trajectories are linear in 2D for each leg, with stationary yaw and dwell. There is no vertical profile, launch sequencing, airspace capacity, wind, collision avoidance or deconfliction constraint. The separation audit is observational and does not affect allocation or the physical energy checks. The controls hold their initial geometry and building inventory fixed for each paired comparison.
