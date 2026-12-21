# Model assumptions

The default is the Phase 0 2,000 m × 2,000 m survey with four grids, four
active positions, six physical UAVs, two initial reserves, and a 90-minute
survey deadline. Survey and travel speeds are 5 and 10 m/s. Baseline capacity
is 270,000 J, survey and travel power are 150 W and 180 W, and the minimum
landing energy is 54,000 J. Camera geometry, building tasks, route cursor,
dispatch, batteries, swap bays, charger queues and service durations are
inherited from the pinned Phase 0 implementation.

| Input | Provenance and interpretation |
|---|---|
| Full 44,872,481 bytes and lightweight 137,825 bytes | Measured serialized artifacts from [the Florence experiment](../../../results/knowledge_transfer/summary.json). |
| Full 0.20773945 s and lightweight 0.00210975 s serialization | Medians of 30 warmed, archived laptop GPU timings in [timing.csv](../../../results/knowledge_transfer/timing.csv). They exclude model loading and radio flight time. Onboard timing applicability is unverified. |
| Serialization energy | Laptop duration multiplied by assumed inclusive 150 W stationary flight power. No separate serialization energy measurement is available. |
| Uplink rate and power | Provisional effective rates 0.1, 0.5, 1, 5, 10, 20 Mbps, with 160 W inclusive of flight maintenance by default. No hover charge is added on top. |
| Setup or acknowledgment delay | Zero in the primary simulator. The separate paired sensitivity uses 0.25 s and 200 W inclusive uplink power. Setup delay is tracked as a separate charged leg. |
| Drop and disconnected-link cases | A known unavailable link bypasses the preservation contract. A separate test uses 25% per-attempt dropout with failure after 25% of nominal wire time. No retry is made. |
| Cached-current check | The calibrated hardware has no measured cache arrival process. An isolated optimistic diagnostic assumes each new observation version already exists at the base. This diagnostic assigns no new cache-creation cost. |

The current checkpoint is a surrogate version keyed by physical UAV,
sortie and count of confirmed observations. It is not a trained detector
and exists only for byte/time/energy accounting. The test applies no
changes to detection quality, inference throughput or mAP. Each retired
aircraft uploads at its actual retirement position with no RF contention.
As long as battery feasibility holds, return can occur after the survey
deadline as in Phase 0. Default rate is constant within each sortie.

Before imposing an upload obligation, the policy checks whether a fresh
sortie at the route entry can safely finish the first new checkpoint,
reserve all its preservation costs and return. If it cannot, it records
the reason and continues without optional preservation for that sortie.
This prevents empty retire/redeploy loops in the low-bandwidth full-model
cases. A known outage likewise prioritizes survey and safe return. These
are fallbacks, not successful uploads. The unanticipated dropout branch
charges work actually performed and records the incomplete transmission
separately from never-attempted uploads.

Route resumption is the successor's Phase 0 `survey_ready` time minus
the preceding retirement time. Observation interruption extends to the
first confirmed successor observation. Each clock is closed separately
and censored at the mission deadline if unresolved. When multiple retirements
occur before any new observation, the observation clock stays open from
the earliest interruption on that grid. Metrics sum grid-seconds, so
parallel interruptions can sum to more than wall time.

The energy model does not calibrate airborne dwell under wind, interference,
shared channel contention, transport overhead, retransmissions, caching
intervals, radio-to-distance coupling or field battery capacity. No actual
radio payload is transmitted. Detector fidelity belongs to the archived
ML experiments. Electronic serialization power, total airborne power during
serialization and transfer, usable battery reserve, and effective rates
must be measured on the intended hardware.

The YAML exposes continuous link rate, inclusive transmit power, setup
latency and serialization time scale. The executed matrix spans 0.1–20 Mbps,
160–200 W inclusive transmission, 0–0.25 s setup, and zero versus
laptop-median serialization duration. The 150 W serialization flight-power
assumption is inherited from the Phase 0 hover model. The combined
latency/power sensitivity does not identify their separate effects.
