# KAHO Phase 1 retirement and preservation evaluation

[Results](RESULTS.md) · [Retirement audit](RETIREMENT_POLICY_AUDIT.md) · [Assumptions](MODEL_ASSUMPTIONS.md) · [Reproduction](REPRODUCIBILITY.md)

This experiment adds guarded fixed and dynamic battery retirement,
checkpoint version awareness, and measured-size transmission costs to
the pinned Phase 0 episode simulator. Dynamic-NoKT is the original
Phase 0 guard and engine. The fixed-versus-dynamic primary comparison
uses the same lightweight transfer obligation. The study models no
detector gain and implements no new allocation. [Phase 0 results](../kaho_mission_v1/RESULTS.md)

- [Protocol YAML](configs/protocol.yaml) records the default, the one-factor sensitivities, and the final seeds.
- [Analytical validation](ANALYTICAL_VALIDATION.md) contains the 10 Mbps reference and controlled checks.
- [Statistical analysis](STATISTICAL_ANALYSIS.md) defines the paired seed-level estimates.
- [Raw missions, landings and gaps](results/raw/) and [event logs](results/events/) contain successful and failed trials.
- [Publication figures](results/figures/) contain vector PDF and 600-DPI PNG.
