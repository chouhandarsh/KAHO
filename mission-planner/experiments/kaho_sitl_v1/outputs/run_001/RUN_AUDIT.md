# Run audit

| Stage | Evidence | Limitation |
|---|---|---|
| Host and software | `environment.json`, `lock.json`, `code_hashes.json` | WSL access denied in the shell. The original KAHO directory has no Git revision. |
| Local simulator routing | `sitl/routing_observed.json`, `sitl/rover_telemetry.jsonl`, `sitl/version_request_ack.json` | Windows rover only. The passive collector observed a simulated armed flag and issued no commands. A separate test requested firmware version and verified its addressed acknowledgement. |
| Building detector and restore | `detector_smoke/development.json`, `detector_smoke/restore_checks.csv` | Real satellite RGB and building weights. No synchronized aircraft image available. |
| Ground truth | `locked_satellite_parents.csv`, `satellite_frame_index.csv`, `label_audit/` | Test labels are clipped footprint annotations. Parent-scoped UID reconciliation is not a persistent flight building ID. |
| H1 and decision | `satellite_h1/` and `satellite_h1_exact/` | Shared donor bank and five event blocks. Conditioning on bank and inherited splits omits uncertainty from retraining and new donors. |
| Continued adaptation | `historical_florence_reproduction/` | Reproduction of historical xBD stream. All 414 saved frame arrays reproduce exactly. |
| Processing latency | `handoff_processing/` | Local wall time and algebraic link assumption. Radio timing, routing contention and service gaps not measured. |
| Static mission checks | `snapshot_checks/` | Declared fixture inputs and fixed finite schedules. No flight, count or mission completion claims. |
| Full mission evaluation | Unavailable | Requires a working aircraft camera stream, world manifest, independently verified labels, calibrated energy and connectivity models, and paired operational runs. |

The inherited split grouped overlapping xBD source imagery before tiling. The new audit found no exact TEST RGB overlap with descriptor or source tiles and no overlap-group crossing in the locked donor study. Near duplicates beyond the inherited geospatial and pixel audit could remain. No threshold, confidence cutoff, source weights or split was changed. The two same-event Harvey directions are retained in the primary analysis and excluded in a sensitivity run. Precision is undefined when no prediction passes the operating threshold.

The initial telemetry collector failed because Windows denied its process-list command. The next run rejected the simulated rover's pre-existing armed flag. The final passive check verified the local process with PowerShell and recorded the flag. Early static tests exposed an unset withdrawal action in the link sorter and a mistaken positional argument in an energy example. Both were corrected, and the final ten tests and the one-command smoke passed. The early attempts remain in the logs. The accelerated COCO evaluator was added to reduce dense-grid processing time and was checked against the direct evaluator without changing inputs, measures or candidate selection.
