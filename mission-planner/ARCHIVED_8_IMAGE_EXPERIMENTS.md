# Archived eight-image experiments

This archive preserves the Stage 10–13 records for the design with eight separate donor ADAPT and eight receiver DESC_B originals per grid. The stage text below records the status at each stage. Stage 11 locked the proposal, Stage 12 calibrated on two directions, and Stage 13 completed the held-out comparison. Its result was inconclusive for predicting cross-grid transfer gains. The [main results](RESULTS.md) cover the separate 32-image environmental similarity comparison and the California–Florence handoff pilot.

## Evidence and reproduction

The original datasets, checkpoints, logs, manifests, predictions and figures remain at their original paths. This table resolves paths from the writable Mission Planner workspace.

| Stage | Evidence in place | Reproduction |
|---|---|---|
| 10 | [Eligibility artifacts and logs](../results/h1_audit/) · [Configuration](../configs/10_audit.yaml) | [Historical commands](../README.md#stage-10-proposed-h1-splits-and-eligibility) |
| 11 | [Locked splits, descriptors and diagnostics](../results/h1/) · [72 saved payloads](../checkpoints/h1/) · [Configuration](../configs/11_h1.yaml) | [Historical commands](../README.md#stage-11-locked-donor-acquisition-and-diagnostic-matrices) |
| 12 | [Validation outputs and logs](../results/h1_validation/) · [Frozen protocol](../results/h1_validation/PROTOCOL.md) · [Input lock](../results/h1_validation/protocol_lock.json) | [Historical commands](../README.md#stage-12-validation-only-and-protocol-lock) |
| 13 | [Original inference and TEST index](../results/h1_test/) · [Formal Stage 13 analysis](results/h1_test/REPORT.md) · [Verified replay](results/h1_test/replay_index.csv) | [Stage 13 reproduction](results/h1_test/README.md) |

The [original experiment log](../EXPERIMENT_LOG.md) records Stages 10–12. The earlier [run_001 satellite analysis](experiments/kaho_sitl_v1/outputs/run_001/RESULTS.md) and its [scientific audit](experiments/kaho_sitl_v1/audits/diagnostic_001/REPORT.md) use the same held-out data with different analyses. They remain separate from the formal Stage 13 estimate.

## Stage 10. H1 domain eligibility audit

The [proposed manifest](../results/h1_audit/proposed_parents.csv) contains 455 fresh parents and 1,798 retained tiles across eight grids from seven events. The design remains pending approval. No new inference, fitting, tuning or target AP evaluation took place.

The audit revisited 933 pairs in 17 post-disaster acquisitions. California was reserved for source development and Florence for the completed pilot. Seven other acquisitions qualified. A satellite catalog is a proxy for a region. After inspecting coordinates and group counts, we divided Hurricane Harvey at 29.725 degrees north in a gap between footprints. This exploratory boundary gives 34 southern and 66 northern overlap groups. Both grids share an acquisition and stay on the test side. Treat them as dependent and report results excluding same-event donor pairs separately. The six proposed test grids represent five events. Neither the grid count nor the pair count is an independent event count.

| Proposed grid | Target role | Parents | Scoring parents | Scoring boxes |
|---|---|---:|---:|---:|
| Midwest flooding | validation | 55 | 21 | 273 |
| Santa Rosa wildfire | validation | 74 | 28 | 2,304 |
| Harvey north | test | 69 | 26 | 2,658 |
| Harvey south | test | 39 | 9 | 553 |
| Hurricane Matthew | test | 40 | 11 | 259 |
| Hurricane Michael | test | 98 | 44 | 2,742 |
| Mexico earthquake | test | 38 | 11 | 4,108 |
| Palu tsunami | test | 42 | 14 | 4,247 |

Every grid has eight complete singleton ADAPT originals and eight other complete singleton DESC_B originals. The remaining groups alternate between VAL and TEST. All 32 roles passed the pilot screens. Only VAL from validation targets and TEST from test targets are designated for scoring. The audit counted clipped labels to check feasibility after assigning roles. No split was redrawn. The 409 prior parents remain outside the new grids. Another 69 parents remain reserved. All cross-role footprint, file, parent, original RGB and retained quadrant checks passed under the available geotransforms.

**Limits.** The six proposed TEST splits contain 14,567 boxes on 460 tiles. At the existing 100 detections per tile, at least 2,266 labels cannot be matched even with ideal predictions. The resulting recall ceilings are 75.51% in Mexico and 71.06% in Palu. Retain standard AP100 as the primary convention. A higher-cap sensitivity analysis would need both inference and evaluation changed and should be identified as motivated by this label-density audit. No validation tile in the two designated VAL splits exceeds the cap. The common descriptor design supports n=2 and 8 only. Eight ADAPT originals do not guarantee eight triggered updates. With only two validation targets, threshold calibration will be exploratory. H1 remains untested.

[Acquisition inventory](../results/h1_audit/acquisitions.csv) | [All role counts and ceilings](../results/h1_audit/proposed_counts.csv) | [Audit summary](../results/h1_audit/summary.json)

## Stage 11. Multi-domain donor acquisition and compatibility diagnostics

The [locked split](../results/h1/locked_parents.csv) supersedes the pending Stage 10 proposal. Its content is unchanged. All 24 donor runs completed on the RTX 5050. No VAL or TEST images or annotations were used in this stage. The step-8 checkpoint is primary. Steps 2 and 4 were collected for later age analyses.

| Check | Measurement |
|---|---:|
| Unlabeled ADAPT and DESC_B originals | 64 + 64 |
| Accepted updates | 192 of 192 |
| Clipped gradient norms | 186 of 192 |
| Steps without foreground regions | 84 of 192 |
| Qualifying predicted regions across orders | 857 |
| Verified packages | 72 including 24 primary |
| Changed elements per primary adapter | 26,926–27,993 of 29,616 |
| Reproduced frozen vectors | 128 of 128 |

Every package restored exactly against the corresponding donor adapter tensors. All 355 registered base entries in both systems were unchanged after each run. Each grid produced three distinct step-8 adapter states. The three orders share all eight contributing originals, so the largest compatibility spread across seeds was just 1.11 × 10⁻¹⁶. These are repeated orders, not independent descriptor samples.

![Uncalibrated compatibility with separate acquisition and receiver observations](../results/h1/K_heatmap.png)

At the pre-existing diagnostic settings τ = 896, ε = 10⁻⁶, the median among 56 distinct ordered cross-grid scores was 0.04049 (range 8.63 × 10⁻⁹ to 0.25760). Median own-grid K was 0.45176. Each receiver ranked its own descriptor highest. Across all 192 rows there was no underflow to zero and no variance required flooring. Symmetry applies to the distance of two fixed Gaussian descriptors. Reversing a handoff changes which ADAPT and DESC_B samples are compared. The separate DESC_B versus DESC_B control matrix is symmetric with a zero diagonal.

**Diagnostic warning.** All three distinct cross-grid scores below 10⁻⁶ involved Matthew as donor, targeting Harvey North, Mexico and Palu. Squared mean differences accounted for 77–83% of the divergence in these pairs. Matthew had zero qualifying object regions over 24 steps. A fresh seed-1729 replay peaked at 0.3404 confidence, below the fixed 0.50 threshold, and reproduced the stored adapter. Only image alignment contributed there. These observations come from different model paths and do not establish causation. Matthew to Michael was particularly unstable. One dimension contributed 26.0% of D. Dropping one original from either descriptor moved D from 10,043 to a range of 5,142–39,285. No settings were changed.

**H1 remains untested.** Within-grid similarity gives no measure of detection improvement or cross-grid donor ranking accuracy. No labeled calibration or new detection results were generated. With only two validation grids, an event-isolated calibration has only two distinct directed external scores if limited to those grids. The three order seeds do not increase that number. Any calibrated decision threshold would be exploratory.

[All rows](../results/h1/compatibility.csv) | [Checkpoints](../results/h1/checkpoints.csv) | [KL figure](../results/h1/D_heatmap.pdf) | [Compatibility figure](../results/h1/K_heatmap.pdf) | [Sensitivity analysis](../results/h1/sensitivity.csv)

## Stage 12. Validation-only transfer and calibration

**The evidence is inconclusive.** With two directed transfers and one external donor per receiver, there is no meaningful within-target rank test. Both source-relative mAP50–95 effects changed sign when the reference became the own adapter. Each paired interval included zero.

| Donor to target | External K | Own K | Source AP50–95 | Own AP50–95 | Donor AP50–95 | Gain vs source (pp) | Gain vs own (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Santa Rosa to Midwest | 0.06519 | 0.34122 | 25.430% | 25.181% | 25.244% | −0.185 [−0.474, +0.048] | +0.063 [−0.034, +0.231] |
| Midwest to Santa Rosa | 0.14150 | 0.67808 | 11.216% | 11.294% | 11.283% | +0.067 [−0.043, +0.140] | −0.011 [−0.076, +0.063] |

These are three-order means at step 8. Step 2 and 4 were diagnostic only. The intervals are 95% paired percentile intervals from 2,000 draws of overlap groups and order seeds within each target. These condition on the donor images and target acquisition. AP50 gains versus source were +0.063 and +0.043 pp respectively, so AP50 has no negative validation direction for source-relative AUROC.

![Paired donor effects on validation](../results/h1_validation/validation_gain.png)

The preselected exploratory rule uses the median of the two validation distances, D ≤ 2099.3137, yielding ζ = 0.09604062 at τ = 896. It accepts Midwest to Santa Rosa and rejects the reverse. For the two mean source-relative AP50–95 gains, AUROC, precision and recall were each 1.0. Applying the same external score and cutoff to own-relative gains gives 0.0 for all three. These extremes are determined by a single positive and a single negative in each comparison. The distinct rule requiring positive ΔK would decline both switches. Changing τ to 448 or 1792 and transforming the same distance boundary leaves decisions unchanged. There is no empirical basis here to select a temperature or assert a deployable threshold.

All four distance baselines produced the same external ordering as KAHO. Uniform random, KAHO and oracle must all choose the only available external donor for each target. Validation cannot demonstrate superior selection. The six held-out grids were excluded from Stage 12 inference and calibration. H1 remains unresolved.

[Primary rows](../results/h1_validation/results.csv) | [Intervals](../results/h1_validation/intervals.csv) | [All steps](../results/h1_validation/all_steps.csv) | [Baseline distances](../results/h1_validation/baselines.csv) | [Frozen protocol](../results/h1_validation/PROTOCOL.md) | [Vector figure](../results/h1_validation/validation_gain.pdf)


## Stage 13. Held-out multi-domain knowledge compatibility validation

**H1 is inconclusive.** The frozen step-8 protocol evaluated 126 transfers over 42 directed pairs in six grids spanning five event blocks. The order-averaged, equal-target Spearman correlation was **-0.155 [-0.322, +0.149]** with a paired 95% percentile interval. Two targets were positive and four negative. Excluding within-Harvey handoffs gave **-0.229 [-0.394, +0.088]**.

The highest-compatibility donor was best on one of six grids. Its mean AP50–95 advantage over uniform random was +0.0282 pp [-0.0159, +0.0561]. The mean gain vs frozen source was +0.0571 pp, and the mean gain relative to own adapters was -0.0180 pp. The exploratory threshold accepted 11 of 42 order-averaged candidates, with three harmful transfers against source and seven against own. GPU replay matched all 150 frozen prediction blocks exactly. Intervals condition on the tested acquisitions, descriptors and donor bank.

[Detailed report](results/h1_test/REPORT.md) | [Full transfer table](results/h1_test/results.csv) | [Ranking figure](results/h1_test/figures/03_per_target_ranking.pdf) | [Verification](results/h1_test/verification.json)
