# KAHO validation results

## SITL and camera

The Windows rover audit and the satellite replays are separate evidence streams.

Mission Planner and the passive receiver shared the local ArduRover process. The receiver recorded 9 heartbeats, 16 attitude packets and 16 position packets from system 1, component 1 over TCP 5762. The audit sent 0 commands.

A separate read-only version request received an accepted acknowledgement from SITL system 1, component 1, addressed to requesting system 246. [ACK record](sitl/version_request_ack.json)

WSL returned `Wsl/E_ACCESSDENIED` in the execution environment. No running Gazebo or synchronized aircraft-camera feed was verified. Native Gazebo capture code was tested for decoding and timing arithmetic with synthetic inputs. No synchronized camera frame, flight motion check, residential-world labels, two-aircraft handoff or closed-loop mission was measured.

The frozen building detector scored 25.43% AP50–95 on 82 Midwest development tiles with 273 xBD footprint boxes. Independent donor and receiver instances matched 216 of 216 paired frame comparisons on the Harvey South engineering run. These are satellite inputs. The [RGB and overlay](detector_smoke/) are examples from development data.

Reconstructed 14,567 original footprint boxes across 460 tiles and reconciled their saved coordinates. The 13,714 parent-scoped IDs identify annotation fragments within an original. A persistent identity across acquisitions was unavailable. See the [audit contact sheet](label_audit/contact_sheet.png).

## Donor ranking in the locked satellite replay

COCO rescoring covered **252 donor comparisons** on 460 TEST tiles across six grids and 5 acquisition-event blocks. Ranking was defined in 36 of 36 fixed comparisons.

**H1 verdict in this replay: contradicted.** The equal-event mean Spearman rho was **-0.217** with a 95% paired event-bootstrap interval **[-0.410, -0.031]** (2,000 draws). Excluding within-Harvey transfers gave -0.251 [-0.444, -0.066]. The donor bank is fixed and shared. Five event blocks give limited uncertainty resolution. The receiver's own K is constant within each decision, so subtracting it leaves the donor ranks unchanged.

## Transfer decisions

| Receiver | Policy | AP50–95 gain (pp) | Transfer rate | Harm among transfers | Harm per decision | Oracle regret (pp) |
|---|---|---:|---:|---:|---:|---:|
| fresh | keep | 0.000 | 0.0% | undefined | 0.0% | 0.097 |
| fresh | expected random | 0.031 | 100.0% | 35.2% | 35.2% | 0.066 |
| fresh | newest | 0.025 | 100.0% | 33.3% | 33.3% | 0.072 |
| fresh | highest K | 0.044 | 100.0% | 33.3% | 33.3% | 0.053 |
| fresh | threshold only | 0.031 | 70.0% | 38.1% | 26.7% | 0.066 |
| fresh | positive DeltaK diagnostic | 0.012 | 10.0% | 0.0% | 0.0% | 0.085 |
| fresh | oracle | 0.097 | 100.0% | 0.0% | 0.0% | 0.000 |
| adapted | keep | 0.000 | 0.0% | undefined | 0.0% | 0.046 |
| adapted | expected random | -0.028 | 100.0% | 54.8% | 54.8% | 0.074 |
| adapted | newest | -0.034 | 100.0% | 60.0% | 60.0% | 0.080 |
| adapted | highest K | -0.015 | 100.0% | 43.3% | 43.3% | 0.061 |
| adapted | threshold only | 0.005 | 70.0% | 28.6% | 20.0% | 0.041 |
| adapted | positive DeltaK diagnostic | 0.000 | 0.0% | undefined | 0.0% | 0.046 |
| adapted | oracle | 0.046 | 70.0% | 0.0% | 0.0% | 0.000 |

The cutoff was fixed from two validation directions. Expected random averages all external candidates. Each rate averages events first. Harm among transfers is the ratio of event-average harm to event-average transfer frequency. Newest uses saved package timestamps, since flight ages were unavailable. The oracle uses future labels only for retrospective scoring.

- Fresh diagnostic versus highest K: paired AP difference -0.032 pp, 95% interval [-0.064, 0.000]. Paired harm per decision difference -33.3 percentage points.
- Fresh diagnostic versus threshold only: paired AP difference -0.019 pp, 95% interval [-0.047, 0.009]. Paired harm per decision difference -26.7 percentage points.
- Adapted diagnostic versus highest K: paired AP difference 0.015 pp, 95% interval [-0.017, 0.042]. Paired harm per decision difference -43.3 percentage points.
- Adapted diagnostic versus threshold only: paired AP difference -0.005 pp, 95% interval [-0.033, 0.025]. Paired harm per decision difference -20.0 percentage points.

**Own-model decision verdict: supported for fewer harmful decisions in the satellite replay.** At the same cutoff, the transfer frequency went from 70.0% to 5.0%. Harm per decision changed by -23.3 percentage points (95% interval [-46.7, -3.3]). The paired AP difference was -0.012 pp [-0.031, 0.003].

[Measurements](satellite_h1/donor_matrix.csv) · [Negative transfers](satellite_h1/negative_transfers.csv) · [Scatterplot](satellite_h1/donor_scatter.png) · [Site estimates](satellite_h1/site_ranking.png) · [Policy gains](satellite_h1/policy_gains.png) · [Paired policy intervals](satellite_h1/policy_contrasts.csv)

[Secondary distance baselines and top-k tests](satellite_h1/selection_baselines.csv) use pair means across the matched adaptation orders.

The accelerated evaluator was compared against 150 direct COCOeval model blocks with maximum absolute metric discrepancy 0. [Scorer comparison](satellite_h1_exact/scorer_equivalence.csv)

## Historical Florence replay

The original known-donor pilot reported exact agreement on 7,813 detections and gains of 0.844 pp immediately and 0.182 pp over the subsequent stream. Those are historical reference values.

The current run repeated the frozen chronological protocol in a separate folder. See [stream outputs](historical_florence_reproduction/) and its prediction-before-update logs.

The rerun matched 414 of 414 archived frame-level prediction arrays.

## Local handoff processing

The 15 warmed trials measured median serialization, verification, loading and first prediction times of 2.13, 2.60, 3.58 and 22.13 ms. The 1102.60 ms ideal link time is arithmetic on actual bytes at 1 Mbps. No connection or radio delay was measured for this benchmark. [Timing plot](handoff_processing/processing.png)

## Mission benefit

**Untested.** No camera-backed closed-loop missions were run. Unique counts, coverage by deadline, reserve demand, communication timing and flight energy remain unavailable. Satellite labels are clipped footprints subject to the 100-detection cap. No online access to evaluator labels was provided.

Static allocation checks enumerated 3 declared fixtures. One explicitly competing fixture can terminate locally with a positive gap to the enumerated optimum. The fixtures verify the objective, candidate admission and resource accounting only. [Snapshot checks](snapshot_checks/checks.csv)
