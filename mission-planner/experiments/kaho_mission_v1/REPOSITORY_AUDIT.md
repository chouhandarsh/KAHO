# Repository and manuscript audit

## Manuscript used

The newest locally available manuscript was
`C:\Users\darsh\Downloads\KAHO (17).pdf`, a 14-page export dated December 20,
2026. Its SHA-256 is
`2e65850aa334d323ac0535caf6ac192cb4a7b20ac35b3c31e53dba8321ea8468`.
The earlier editable `main.tex` from `KAHO (1).zip` has SHA-256
`9ca9f21be31d451c617c2d0319a198229334eaf12fcf3ef208f07381e3282689`
and is the basis of the existing Phase 1 equation mapping. The latest PDF
was used to check the current operational semantics.

- PDF pp. 3–4 define G1–G5 and a deadline for survey completion.
  Phase 1 already implemented these estimators. Phase 0 takes the physical
  fleet and initial active positions from configuration.
- PDF pp. 5–6, Eqs. 11–14 and 20/20a, support a distinct workload ledger,
  integrated power use, and checking recovery before dispatch or the next
  flight operation. The energy implementation here specializes Eq. 14 to
  piecewise constant power. The Eq. 20 knowledge-upload component is zero.
- PDF p. 10 Eq. 55 defines a readiness-based interruption for one incumbent.
  This study reports loss of survey service through the first confirmed
  successor observation and logs readiness separately.
- PDF p. 12 describes deployment validation. Phase 0 tests simulator
  mechanics and schedules. It leaves reserve sizing and policy comparisons
  to later experiments.

The paths and hashes of the exact executed Python modules and YAML
configuration are in [configuration and provenance](results/raw/configuration_and_provenance.json).

## Existing evidence and reuse decisions

| Source inspected | What already exists | Role in this phase |
|---|---|---|
| [Phase 1 equations](../kaho_active_fleet_v1/src/equations.py), [static routes](../kaho_active_fleet_v1/src/routes.py), [exact static allocation](../kaho_active_fleet_v1/src/fleet.py), [results](../kaho_active_fleet_v1/RESULTS.md) | G1–G5, Cartesian strips, explicit follow-up travel and turns, energy and deadline feasibility. G5 underestimated the route-class minimum in 119 of 150 random cases. Phase 1 assumed one sortie per UAV and retains failed trials. | Reuse the semantics of explicit legs, separate survey and return clocks, a safety reserve, and no duplicate credit. New routes track camera cells and persistent cursors. |
| [Mission snapshot](../kaho_sitl_v1/mission_snapshot.py) and [implementation map](../kaho_sitl_v1/MANUSCRIPT_MAP.md) | Static fixtures for capacity, recovery thresholds, readiness and allocation, plus reserve illustrations. | Retain as separate evidence. This phase uses fixed FIFO and finite physical resources in a dynamic event ledger. |
| [Prior SITL result](../kaho_sitl_v1/outputs/run_001/RESULTS.md) and [camera instructions](../kaho_sitl_v1/README.md#resume-the-camera-stage) | Read-only local Rover telemetry passed. The earlier run has no verified synchronized flight camera, energy trace, or closed-loop survey. | Mission Planner and ArduPilot are future integration points. Phase 0 uses synthetic coordinates and no vehicle connection. |
| [xBD inventory](../../../audit/xbd/parents.csv), [pilot split](../../../results/transfer/splits/parents.csv), [image data](../../../data/) | Satellite acquisitions, geographic footprints, and building-box experiments. The imagery is not a calibrated onboard camera or aircraft trajectory dataset. | Inspected for context. Synthetic cells and building coordinates are independent of these splits. |
| [California detector verification](../../../results/source_training/verified.json), [Florence transfer](../../../results/knowledge_transfer/summary.json), [replacement results](../../../results/replacement/summary.json) | A single-class YOLOv8s source, 7,813 exactly reconstructed donor detections in the fixed pilot, and an archived adaptation continuity comparison. | AP, processing timings and model payloads remain in their original studies. No AP, network or detector calibration enters the simulator. |
| [Eight-image held-out report](../../results/h1_test/REPORT.md) | Environmental compatibility did not establish predictive H1 for cross-grid gains. | Separate satellite evidence. |
| [Local coverage-planner reference](../../external/CPP-SearchRescue/README.md) | Existing external coverage-planner example. | No NOPP code is incorporated. The mission consumes a route-planner interface. |

At runtime the script checks all seven previously measured Phase 1 artifacts
against the prior recorded SHA-256 values, including the waypoint archive and
failed fleet trials. This study writes in `experiments/kaho_mission_v1`.
