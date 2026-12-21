# Analytical and controlled validation

For the zero-serialization reference, 10 Mbps is 10,000,000 bit/s and
the power for the entire airborne transmission is 160 W.

| Payload | Bytes | Eq. (18) wire time (s) | Eq. (19) energy (J) |
|---|---:|---:|---:|
| KAHO | 137,825 | 0.1102600 | 17.641600 |
| Full inference state | 44,872,481 | 35.8979848 | 5,743.677568 |
| Full minus KAHO | 44,734,656 | 35.7877248 | 5,726.035968 |

Return energy is 18 J/m under the nominal flat-plane travel model. The
analytical sweep uses 0, 100, 300, 500, 750, 1,000 and 1,400 m and each
of six bandwidths. Eqs. (20) and (21) add landing reserve and
preservation energy, then divide by the full pack and multiply by 100.

| Return distance (m) | Return energy (J) | NoKT threshold | KAHO threshold at 10 Mbps | Full threshold at 10 Mbps |
|---:|---:|---:|---:|---:|
| 0 | 0 | 20.0000% | 20.0065% | 22.1273% |
| 100 | 1,800 | 20.6667% | 20.6732% | 22.7940% |
| 300 | 5,400 | 22.0000% | 22.0065% | 24.1273% |
| 500 | 9,000 | 23.3333% | 23.3399% | 25.4606% |
| 750 | 13,500 | 25.0000% | 25.0065% | 27.1273% |
| 1,000 | 18,000 | 26.6667% | 26.6732% | 28.7940% |
| 1,400 | 25,200 | 29.3333% | 29.3399% | 31.4606% |

The Python implementation is cross-checked against rational arithmetic
in [analytical_reference.csv](results/development/analytical_reference.csv).
It verifies increasing return cost with distance, inverse-rate transmission
time and increased cost for larger payloads. This validates the stated
algebra and its numerical implementation under the input assumptions.

Dynamic-NoKT reproduced **all 30 original Phase 0 default missions**,
including every recorded metric and the byte-identical event logs. The
[reproduction ledger](results/development/phase0_reproduction.csv) stores
the original matching hashes.

In the Phase 0 Control B, retirement is at 25 s, the successor reaches
the saved route cursor and enters survey at 40 s, and its first confirmed
observation is at 60 s. The two delays are therefore **15 s** and
**35 s**. The tests also check current-checkpoint cache reuse, rejection
of a stale cache hit, counted and uncredited partial transmissions,
recovery under unavailable or unaffordable links, preservation energy
in the pack ledger, fixed-threshold override and deadline censoring
when no successor can launch. [Tests](tests/test_retirement.py)
