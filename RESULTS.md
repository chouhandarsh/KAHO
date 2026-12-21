# KAHO | Southern California and Hurricane Florence

[Consolidated report](results/report/KAHO_validation.pdf) | [Paper section](results/report/paper_section.tex) | [Research archive](results/report/KAHO_research_bundle.zip)

Stages 3 through 8 appear in chronological order below. Earlier status statements describe the stage when recorded. Stage 9 summarizes the completed single-event pilot.

## Finding

The frozen YOLOv8s features distinguished these two xBD acquisitions. With 32 original images per group, mean compatibility was **0.870 within Southern California** and **0.295 between Southern California and Florence**. Each of three sampling seeds gave a higher within-California score than either cross-event score.

**H1 is still untested.** This experiment measures how distributions of image features differ. No detector was trained on xBD, no adapter was transferred and no change in building detection accuracy was measured. Neither a transfer threshold nor a claim about negative transfer follows from these results.

![Source-only PCA projection and measured compatibility for each sampling seed](results/similarity/similarity.png)

## The requested 150-image groups

The 307 Southern California originals were randomly grouped by overlapping footprints. Two disjoint groups of 150 were selected, leaving 7 unused. The 150 images in A came from 110 overlap groups and the 150 in B came from 113. Both groups were captured in the same satellite acquisition. Hurricane Florence supplied 32 separate descriptor images. The other 76 Florence images were excluded from feature extraction.

| Comparison | Original images | Symmetric KL ↓ | Compatibility K ↑ |
|---|---:|---:|---:|
| California A vs California B | 150 vs 150 | 23.98 | 0.974 |
| California A vs Florence | 150 vs 32 | 960.72 | 0.342 |
| California B vs Florence | 150 vs 32 | 1,052.80 | 0.309 |

The sample sizes differ across rows. A larger sample provides more precise mean and variance estimates and can make two draws from the same distribution look closer. The equal-size analysis below addresses this issue.

## Equal-size comparison

Each California arm supplied three non-overlapping panels of 32 originals. Each original in a panel came from a distinct footprint group. Florence supplied the same 32 descriptor images throughout. The 896-dimensional descriptor uses the pooled outputs of three backbone scales. A larger K indicates greater feature similarity. K is not a probability of successful transfer.

| Sampling seed | California A vs B | A vs Florence | B vs Florence |
|---|---:|---:|---:|
| 1729 | 0.863 | 0.296 | 0.302 |
| 2718 | 0.875 | 0.368 | 0.238 |
| 31415 | 0.873 | 0.342 | 0.227 |
| Mean K | **0.870** | **0.335** | **0.256** |

The mean paired gap in K was **+0.575** with a conditional 95% bootstrap percentile interval of **[+0.390, +0.654]**. We resampled both panels and original images 2,000 times, keeping the same resampled Florence set across all contrasts in each replicate. The bootstrap mean gap was 0.539. Small samples can bias this nonlinear estimate. The interval describes uncertainty within these acquisitions. It cannot quantify uncertainty across new disasters or satellites.

The corresponding mean symmetric KL distances were 124.38 and 1,106.02, a cross-event to within-event ratio of **8.89**. The ordering holds for every fixed positive temperature. The displayed K values use τ = d = 896 and ε = 10⁻⁶, fixed before feature extraction. No dimension hit the variance floor in the reported full or 32-image comparisons. No single dimension contributed more than 5.6% of the distance in any of these comparisons.

### Additional check within Florence

After the primary comparison, we split the 32 Florence descriptor images into two groups of 16 and selected 16 images from each matched California panel. Across three seeds, mean K was **0.806 within Florence**, **0.733 within California** and **0.205 across the events**. For every seed both within-event scores exceeded all four cross-event scores. This exploratory check reused the same images and provides no independent replication.

## Threats to validity

- Only one acquisition per event was used. California imagery came from WorldView-2 on 14 November 2018. Florence imagery came from GeoEye-1 on 20 September 2018. The sun elevations were 35.9° and 53.7°. Location, sensor, viewing conditions and hazard are confounded. The study cannot isolate the visual effect of flooding.
- There were 81 intersecting footprint pairs in the California acquisition and 6 in the selected Florence acquisition. Groups stayed together across roles. Nearby areas may still be correlated, and the supplied footprints may contain errors.
- xBD contains satellite imagery. The checkpoint was trained on drone imagery for people and vehicles, with no building class in the stored detection head. Drone performance and building detection require separate evaluation.
- No object boxes or masks entered this diagnostic. Noise in future polygon-to-box conversion and drift during continual adaptation remain unmeasured. Formal validation requires disjoint adaptation, descriptor, calibration and evaluation sets plus separate validation and test targets.

## Reproducibility

All 332 vectors matched exactly on a second GPU extraction. Four unit tests passed, including the two-direction full-matrix KL check on 48 random cases. See [commands and assumptions](README.md), [group assignments](results/similarity/manifest.csv), [acquisition metadata](results/similarity/acquisitions.csv), [primary measurements](results/similarity/similarity.csv), [within-Florence control](results/similarity/within_florence_control.csv) and [summary statistics](results/similarity/summary.json).

## Stage 4. Single-event handoff data and method audit

The frozen [split manifest](results/transfer/splits/parents.csv) covers 409 originals and 1,614 retained tiles. The [method audit](EXPERIMENT_LOG.md) explains the existing serialization gap and proposed single-class YOLO port. The [summary](results/transfer/splits/summary.json) contains preparation counts only.

| Region and role | Parents | Overlap groups | Tiles | Building boxes |
|---|---:|---:|---:|---:|
| California TRAIN | 261 | 190 | 1030 | 3662 |
| California SOURCE_VAL | 46 | 39 | 180 | 921 |
| Florence ADAPT | 24 | 20 | 96 | unlabeled |
| Florence DESC_B | 32 | 32 | 128 | unlabeled |
| Florence VAL | 10 | 9 | 40 | 145 |
| Florence STREAM | 12 | 12 | 46 | 299 |
| Florence TEST | 24 | 23 | 94 | 331 |

The first run detected duplicate black quadrants across STREAM and TEST. Excluding 22 all-zero tiles across both regions resolved the collision. Six tests passed, including verification of every retained tile, label bounds and cross-role separation. No positive-area overlap across roles was detected using the inventory bounds. The 5,358 boxes include clipped fragments. Training includes 702 background-only tiles, so monitor source recall and foreground counts. The 24 TEST parents include 20 with building annotations.

The pilot cannot estimate performance across disasters or real UAV flights. No training, adaptation, replacement or inference metrics were produced in this stage. H1 remains untested.

## Stage 5. California building detector

The single-class YOLOv8s selected at epoch 6 achieved **61.70% AP50 and 28.52% AP50–95** on the California validation split. For one class these are also the mAP values. At 0.25 confidence and 0.50 IoU, precision was 75.21% and recall was 57.33%. Of 702 detections, 528 matched boxes and 174 were false positives. There were 393 missed boxes among 921 labels on 180 tiles from 46 originals.

![Measured California validation metrics](results/source_training/validation.png)

Training stopped after epoch 14. The highest AP50 occurred at epoch 10 (62.78%), when AP50–95 was 26.99%. Selection used AP50–95 throughout. The lower performance at stricter overlap thresholds and missed boxes warrant caution about localization and foreground availability for adaptation. Clipping buildings at tile edges can affect both. The validation images come from one acquisition and were used to choose the epoch. These numbers do not measure generalization to Florence or to UAV imagery.

All 180 prediction arrays and metrics matched exactly after reloading the source state into a fresh model on the same GPU. Frozen backbone parameters and buffers matched the original checkpoint. This verifies the source save and reload path only. Adapter transfer, adaptation gain and H1 remain untested.

[Epoch CSV](results/source_training/epochs.csv) · [Verification JSON](results/source_training/verified.json) · [Vector plot](results/source_training/validation.pdf) · [Training log](results/source_training/train.log)

## Stage 6. Continual adaptation on unlabeled Florence imagery

All nine payloads reconstructed the donor's registered state exactly in a separate source instance. Each was 137,825 bytes including metadata and descriptor. All 355 base state entries remained unchanged. Enabling zero-residual adapters initially reproduced the predictions on all 96 ADAPT tiles. The source pass collected 1,030 samples per scale and 1,029 predicted building regions. No Florence scoring labels were used.

| Order seed | Updates | Predicted regions | Steps without regions | Changed adapter elements at step 24 | Final pre-update image loss | Frozen replay loss |
|---|---:|---:|---:|---:|---:|---:|
| 1729 | 24/24 | 37 | 10 | 28,718 | 32.04 | 43.93 |
| 2718 | 24/24 | 35 | 10 | 28,722 | 32.44 | 44.62 |
| 31415 | 24/24 | 35 | 11 | 28,659 | 33.09 | 44.44 |

![Measured pre-update image alignment loss and frozen replay](results/continual_tta/alignment.png)

**The gate skipped zero steps.** Each order crossed the source threshold 21 times. The moving-average trigger fired 24 times because its zero-initialized baseline lagged the rising discrepancy. The smallest observed ratio was 9.61 versus a 1.05 trigger. All 72 gradient norms exceeded the clipping threshold. The weighted object loss summed to only 0.000255%–0.000285% of summed image loss across orders. These runs primarily test image alignment, with no demonstrated computational savings from selective updates.

The moving target mean starts at the source mean, so loss can increase even under frozen weights. Replaying the same orders with frozen features gave higher step-24 discrepancies than the online runs. This comparison measures the feature objective before the last update. It cannot establish improved detection, successful held-out handoff or H1. The three orders share images. No TEST or STREAM evaluations occurred.

[Checkpoint table](results/continual_tta/checkpoints.csv) · [Replay measurements](results/continual_tta/replay.csv) · [Diagnostics](results/continual_tta/diagnostics.json) · [Vector figure](results/continual_tta/alignment.pdf)

## Stage 7. Held-out Hurricane Florence handoff

**The reserve recovered the donor's immediate predictions exactly in all three orders.** The adapted detector improved average precision and recall on this held-out sample, with lower precision at the fixed operating point. This experiment uses a known donor from the same event. It does not test whether compatibility ranks donors or predicts transfer gain across grids. H1 remains open.

| Detector | Building AP50 | Building AP50–95 | Precision | Recall |
|---|---:|---:|---:|---:|
| A, California source | 41.90% | 19.74% | 78.72% | 22.36% |
| B, adapted donor | 43.46% | 20.58% | 77.36% | 24.77% |
| C, reserve before | 41.90% | 19.74% | 78.72% | 22.36% |
| C, reserve after | 43.46% | 20.58% | 77.36% | 24.77% |

These are arithmetic means across orders. The sole class is building, so class AP equals mAP. The same 331 box labels on 94 tiles from 24 parents were scored each time. At 0.25 confidence and 0.50 IoU, the source made 74 correct detections and 20 false positives. After transfer the reserve averaged 82 correct and 24 false positives. It still missed 249 labeled boxes on average. Precision fell 1.37 percentage points while recall rose 2.42 points.

| Seed | B minus A AP50 (pp) | B minus A AP50–95 (pp) | Absolute B vs C-after AP gap at both metrics (pp) |
|---|---:|---:|---:|
| 1729 | +1.686 | +0.897 | 0 |
| 2718 | +1.654 | +0.862 | 0 |
| 31415 | +1.356 | +0.773 | 0 |
| Mean | +1.565 | +0.844 | 0 |

The reserve's mean absolute before/after changes were 1.565 and 0.844 points. All changes were positive. Paired 95% percentile intervals for the gains were [0.57, 3.28] and [0.54, 1.30] points respectively, conditional on this event and source checkpoint. The 2,000 bootstrap replicates resampled 23 geographic overlap groups and three adaptation orders. The seeds reorder the same 24 adaptation parents. Nearby groups can still be correlated. The intervals omit uncertainty from retraining, new adaptation data, other acquisitions and UAV flight conditions.

![Held-out performance](results/knowledge_transfer/accuracy.png)

The post-transfer reserve matched 2,617, 2,615 and 2,581 donor detections respectively at the AP score floor. All 282 tile comparisons had identical counts, coordinates, classes and scores. The pre-transfer reserve also matched A exactly. The replayed donors changed predictions on 70 of 94 tiles per order relative to A. The 355 base entries, 12 adapter entries, 171 named buffers and detection grid caches passed the verification checks. Buffers overlap the base count. No missing or extra state keys were accepted.

### Transport cost

The complete inference state with adapters measured 44,872,481 bytes in memory. Each package including the descriptor and metadata measured 137,825 bytes, a 99.69% reduction or 325.58-fold size ratio. This requires a compatible source already resident at C. The full state excludes optimizer history. No full adapted state was loaded into C.

| Processing operation | Median over 30 warmed measurements |
|---|---:|
| Package serialization | 2.110 ms |
| Package decoding and validation | 1.994 ms |
| Strict restoration into resident model | 2.775 ms |
| Combined package processing | 6.745 ms |
| Full state serialization | 207.739 ms |
| Full state CPU deserialization | 46.849 ms |

The combined median uses per-trial sums. Its interquartile range was 6.02–33.91 ms. Seed-block medians in execution order were 34.56, 6.70 and 5.91 ms. Hardware and run-order effects are confounded. These measurements exclude loading a source model, disk I/O, descriptor extraction and networking. Full-state timings omit installation into a model. At an assumed 10 Mbps, ideal one-way transmission alone would take 110.26 ms for the package and 35.90 seconds for the full state. No radio transmission was measured.

[Raw results](results/knowledge_transfer/results.csv) · [Differences](results/knowledge_transfer/differences.csv) · [Timings](results/knowledge_transfer/timing.csv) · [Intervals](results/knowledge_transfer/bootstrap.json) · [Accuracy PDF](results/knowledge_transfer/accuracy.pdf) · [Gain PDF](results/knowledge_transfer/gain.pdf) · [Size PDF](results/knowledge_transfer/size.pdf)

## Stage 8. Replacement on the reserved Florence stream

**KAHO gave a small pooled improvement over conventional replacement.** Its advantage varied across the stream and reversed in the final four parents. Uninterrupted adaptation and KAHO had similar pooled AP. The data do not establish statistical equivalence or reliable recovery over other flights.

| Strategy | Pooled mAP50 | Pooled mAP50–95 | Precision | Recall | Mean matched boxes |
|---|---:|---:|---:|---:|---:|
| Conventional | 39.17% | 19.22% | 79.12% | 24.08% | 72 |
| KAHO | 40.18% | 19.40% | 80.00% | 25.42% | 76 |
| Uninterrupted | 40.16% | 19.41% | 80.34% | 26.42% | 79 |

The 12 original images contributed 46 tiles and 299 building boxes. The sole class AP equals mAP. At score 0.25 and IoU 0.50, KAHO matched four more boxes than conventional replacement, with 19 false positives for both. It still missed 223 boxes. Pooled KAHO minus conventional gains were +1.018 points at AP50 and +0.182 points at AP50–95, calculated before rounding. Per-seed AP50–95 gains were +0.107, +0.238 and +0.202 points. Compared with uninterrupted adaptation the mean differences were +0.028 points at AP50 and −0.004 at AP50–95, with recall lower by 1.003 points.

| Window | Labels | Conventional AP50–95 | KAHO AP50–95 | Uninterrupted AP50–95 |
|---|---:|---:|---:|---:|
| First parent | 4 | 19.88% | 24.93% | 24.93% |
| Subsequent parents 2–12 | 295 | 19.37% | 19.50% | 19.52% |
| First four | 24 | 5.34% | 6.15% | 6.15% |
| Middle four | 138 | 18.96% | 19.56% | 19.67% |
| Last four | 137 | 22.42% | 22.23% | 22.20% |

**Immediate accuracy needs caution.** KAHO and uninterrupted predictions were identical on every first-parent tile. The first parent had just four labels. Across all strategies and seeds its maximum confidence was 0.0264. AP ranks detections down to 0.001. At the fixed 0.25 operating threshold all strategies returned zero detections for parents 1–4. Recall was zero and precision was undefined. The evaluator records a zero placeholder for precision when there are no predictions. See confidence.csv for explicit flags. All strategies first crossed the threshold on parent 5, which alone had 87 labels. This shift in scene composition prevents a causal claim about recovery speed.

![Pooled prefix metrics and paired differences](results/replacement/cumulative.png)

All three strategies updated on all 12 parents for every seed. The seeded orders vary only the preceding donor adaptation. The replacement stream uses one fixed manifest order, so the conventional predictions repeat exactly. Shading depicts the observed seed range. One short satellite sequence cannot quantify across-flight uncertainty. No radio outages, transfer delay, energy costs or missing frames were simulated. This comparison addresses replacement with a known donor. It leaves the multi-domain compatibility hypothesis H1 untested.

[Window results](results/replacement/results.csv) · [Cumulative CSV](results/replacement/cumulative.csv) · [Differences](results/replacement/differences.csv) · [Confidence audit](results/replacement/confidence.csv) · [Line plot PDF](results/replacement/cumulative.pdf) · [Bar plot PDF](results/replacement/windows.pdf)

## Stage 9. Consolidated report

[PDF](results/report/KAHO_validation.pdf) | [Audit record](results/report/audit.json) | [LaTeX section](results/report/paper_section.tex) | [Tables](results/report/tables) | [Figures](results/report/figures)

Rescoring the archived predictions reproduced one source validation row, all 12 fixed evaluations and 54 stream window rows. The reserve matched 7,813 donor predictions. KAHO gained 0.844 AP50-95 points for immediate handoff and 0.182 points for the pooled replacement stream over its respective conventional baseline. Gains reversed in the final stream window. The experiment leaves H1 unresolved because it includes no multi-donor ranking or threshold test.

## Stage 10. H1 domain eligibility audit

The [proposed manifest](results/h1_audit/proposed_parents.csv) contains 455 fresh parents and 1,798 retained tiles across eight grids from seven events. The design remains pending approval. No new inference, fitting, tuning or target AP evaluation took place.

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

[Acquisition inventory](results/h1_audit/acquisitions.csv) | [All role counts and ceilings](results/h1_audit/proposed_counts.csv) | [Audit summary](results/h1_audit/summary.json)

## Stage 11. Multi-domain donor acquisition and compatibility diagnostics

The [locked split](results/h1/locked_parents.csv) supersedes the pending Stage 10 proposal. Its content is unchanged. All 24 donor runs completed on the RTX 5050. No VAL or TEST images or annotations were used in this stage. The step-8 checkpoint is primary. Steps 2 and 4 were collected for later age analyses.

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

![Uncalibrated compatibility with separate acquisition and receiver observations](results/h1/K_heatmap.png)

At the pre-existing diagnostic settings τ = 896, ε = 10⁻⁶, the median among 56 distinct ordered cross-grid scores was 0.04049 (range 8.63 × 10⁻⁹ to 0.25760). Median own-grid K was 0.45176. Each receiver ranked its own descriptor highest. Across all 192 rows there was no underflow to zero and no variance required flooring. Symmetry applies to the distance of two fixed Gaussian descriptors. Reversing a handoff changes which ADAPT and DESC_B samples are compared. The separate DESC_B versus DESC_B control matrix is symmetric with a zero diagonal.

**Diagnostic warning.** All three distinct cross-grid scores below 10⁻⁶ involved Matthew as donor, targeting Harvey North, Mexico and Palu. Squared mean differences accounted for 77–83% of the divergence in these pairs. Matthew had zero qualifying object regions over 24 steps. A fresh seed-1729 replay peaked at 0.3404 confidence, below the fixed 0.50 threshold, and reproduced the stored adapter. Only image alignment contributed there. These observations come from different model paths and do not establish causation. Matthew to Michael was particularly unstable. One dimension contributed 26.0% of D. Dropping one original from either descriptor moved D from 10,043 to a range of 5,142–39,285. No settings were changed.

**H1 remains untested.** Within-grid similarity gives no measure of detection improvement or cross-grid donor ranking accuracy. No labeled calibration or new detection results were generated. With only two validation grids, an event-isolated calibration has only two distinct directed external scores if limited to those grids. The three order seeds do not increase that number. Any calibrated decision threshold would be exploratory.

[All rows](results/h1/compatibility.csv) | [Checkpoints](results/h1/checkpoints.csv) | [KL figure](results/h1/D_heatmap.pdf) | [Compatibility figure](results/h1/K_heatmap.pdf) | [Sensitivity analysis](results/h1/sensitivity.csv)

## Stage 12. Validation-only transfer and calibration

**The evidence is inconclusive.** With two directed transfers and one external donor per receiver, there is no meaningful within-target rank test. Both source-relative mAP50–95 effects changed sign when the reference became the own adapter. Each paired interval included zero.

| Donor to target | External K | Own K | Source AP50–95 | Own AP50–95 | Donor AP50–95 | Gain vs source (pp) | Gain vs own (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Santa Rosa to Midwest | 0.06519 | 0.34122 | 25.430% | 25.181% | 25.244% | −0.185 [−0.474, +0.048] | +0.063 [−0.034, +0.231] |
| Midwest to Santa Rosa | 0.14150 | 0.67808 | 11.216% | 11.294% | 11.283% | +0.067 [−0.043, +0.140] | −0.011 [−0.076, +0.063] |

These are three-order means at step 8. Step 2 and 4 were diagnostic only. The intervals are 95% paired percentile intervals from 2,000 draws of overlap groups and order seeds within each target. These condition on the donor images and target acquisition. AP50 gains versus source were +0.063 and +0.043 pp respectively, so AP50 has no negative validation direction for source-relative AUROC.

![Paired donor effects on validation](results/h1_validation/validation_gain.png)

The preselected exploratory rule uses the median of the two validation distances, D ≤ 2099.3137, yielding ζ = 0.09604062 at τ = 896. It accepts Midwest to Santa Rosa and rejects the reverse. For the two mean source-relative AP50–95 gains, AUROC, precision and recall were each 1.0. Applying the same external score and cutoff to own-relative gains gives 0.0 for all three. These extremes are determined by a single positive and a single negative in each comparison. The distinct rule requiring positive ΔK would decline both switches. Changing τ to 448 or 1792 and transforming the same distance boundary leaves decisions unchanged. There is no empirical basis here to select a temperature or assert a deployable threshold.

All four distance baselines produced the same external ordering as KAHO. Uniform random, KAHO and oracle must all choose the only available external donor for each target. Validation cannot demonstrate superior selection. The six held-out grids were excluded from Stage 12 inference and calibration. H1 remains unresolved.

[Primary rows](results/h1_validation/results.csv) | [Intervals](results/h1_validation/intervals.csv) | [All steps](results/h1_validation/all_steps.csv) | [Baseline distances](results/h1_validation/baselines.csv) | [Frozen protocol](results/h1_validation/PROTOCOL.md) | [Vector figure](results/h1_validation/validation_gain.pdf)
