# KAHO experimental results

[Consolidated report](results/report/KAHO_validation.pdf) · [Paper section](results/report/paper_section.tex) · [Reproduction](README.md) · [Eight-image archive](ARCHIVED_8_IMAGE_EXPERIMENTS.md)

## Environmental similarity with 32 originals per group

Frozen YOLOv8s features distinguished the two sampled xBD acquisitions. Mean compatibility was **0.870 within Southern California** and **0.295 between Southern California and Hurricane Florence**. Each of three sampling seeds gave a higher within-California score than either cross-event score.

Each California arm supplied three non-overlapping panels of 32 originals. Each original in a panel came from a distinct footprint group. Florence supplied the same 32 descriptor originals throughout. The frozen VisDrone YOLOv8s backbone produced one 896-dimensional vector per original by pooling three feature scales. Compatibility is a similarity score.

| Sampling seed | California A vs B | A vs Florence | B vs Florence |
|---|---:|---:|---:|
| 1729 | 0.863 | 0.296 | 0.302 |
| 2718 | 0.875 | 0.368 | 0.238 |
| 31415 | 0.873 | 0.342 | 0.227 |
| Mean K | **0.870** | **0.335** | **0.256** |

The paired gap in mean K was **+0.575** with a conditional 95% bootstrap percentile interval of **[+0.390, +0.654]**. The 2,000 draws resampled panels and originals, with the same Florence sample shared across contrasts within each draw. The corresponding mean symmetric KL distances were 124.38 and 1,106.02, a cross-event to within-event ratio of **8.89**. The score used τ = 896 and ε = 10⁻⁶. No reported comparison hit the floor. Only one acquisition per event was used, so sensor, location, viewing conditions and hazard are confounded.

![Source-only PCA projection and measured compatibility for each sampling seed](../results/similarity/similarity.png)

The 32-image study evaluated environmental feature similarity without detection outcomes. **Whether compatibility predicts cross-grid transfer benefit remains unresolved.** The separate [archived eight-image evaluation](ARCHIVED_8_IMAGE_EXPERIMENTS.md#stage-13-held-out-multi-domain-knowledge-compatibility-validation) was inconclusive. The Florence experiments below evaluate a known donor.

[Group assignments](../results/similarity/manifest.csv) · [Acquisition metadata](../results/similarity/acquisitions.csv) · [All original measurements and controls](../results/similarity/) · [Historical full-group and 16-image summaries](../RESULTS.md#the-requested-150-image-groups)

## Stage 4. Single-event handoff data and method audit

The frozen [split manifest](../results/transfer/splits/parents.csv) covers 409 originals and 1,614 retained tiles. The [method audit](../EXPERIMENT_LOG.md) records the original audit and the decisions behind the single-class YOLO port. The [summary](../results/transfer/splits/summary.json) contains preparation counts only.

| Region and role | Parents | Overlap groups | Tiles | Building boxes |
|---|---:|---:|---:|---:|
| California TRAIN | 261 | 190 | 1030 | 3662 |
| California SOURCE_VAL | 46 | 39 | 180 | 921 |
| Florence ADAPT | 24 | 20 | 96 | unlabeled |
| Florence DESC_B | 32 | 32 | 128 | unlabeled |
| Florence VAL | 10 | 9 | 40 | 145 |
| Florence STREAM | 12 | 12 | 46 | 299 |
| Florence TEST | 24 | 23 | 94 | 331 |

The first run detected duplicate black quadrants across STREAM and TEST. Excluding 22 all-zero tiles across both regions resolved the collision. Six tests passed, including verification of every retained tile, label bounds and cross-role separation. No positive-area overlap across roles was detected using the inventory bounds. The 5,358 boxes include clipped fragments. Training includes 702 background-only tiles. The 24 TEST parents include 20 with building annotations.

## Stage 5. California building detector

The single-class YOLOv8s selected at epoch 6 achieved **61.70% AP50 and 28.52% AP50–95** on the California validation split. For one class these are also the mAP values. At 0.25 confidence and 0.50 IoU, precision was 75.21% and recall was 57.33%. Of 702 detections, 528 matched boxes and 174 were false positives. There were 393 missed boxes among 921 labels on 180 tiles from 46 originals.

![Measured California validation metrics](../results/source_training/validation.png)

Training stopped after epoch 14. The highest AP50 occurred at epoch 10 (62.78%), when AP50–95 was 26.99%. Selection used AP50–95 throughout. The lower performance at stricter overlap thresholds and missed boxes warrant caution about localization and foreground availability for adaptation. Clipping buildings at tile edges can affect both. The validation images come from one acquisition and were used to choose the epoch. These numbers do not measure generalization to Florence or to UAV imagery.

All 180 prediction arrays and metrics matched exactly after reloading the source state into a fresh model on the same GPU. Frozen backbone parameters and buffers matched the original checkpoint.

[Epoch CSV](../results/source_training/epochs.csv) · [Verification JSON](../results/source_training/verified.json) · [Vector plot](../results/source_training/validation.pdf) · [Training log](../results/source_training/train.log)

## Stage 6. Continual adaptation on unlabeled Florence imagery

All nine payloads reconstructed the donor's registered state exactly in a separate source instance. Each was 137,825 bytes including metadata and descriptor. All 355 base state entries remained unchanged. Enabling zero-residual adapters initially reproduced the predictions on all 96 ADAPT tiles. The source pass collected 1,030 samples per scale and 1,029 predicted building regions. No Florence scoring labels were used.

| Order seed | Updates | Predicted regions | Steps without regions | Changed adapter elements at step 24 | Final pre-update image loss | Frozen replay loss |
|---|---:|---:|---:|---:|---:|---:|
| 1729 | 24/24 | 37 | 10 | 28,718 | 32.04 | 43.93 |
| 2718 | 24/24 | 35 | 10 | 28,722 | 32.44 | 44.62 |
| 31415 | 24/24 | 35 | 11 | 28,659 | 33.09 | 44.44 |

![Measured pre-update image alignment loss and frozen replay](../results/continual_tta/alignment.png)

**The gate skipped zero steps.** Each order crossed the source threshold 21 times. The moving-average trigger fired 24 times because its zero-initialized baseline lagged the rising discrepancy. The smallest observed ratio was 9.61 versus a 1.05 trigger. All 72 gradient norms exceeded the clipping threshold. The weighted object loss summed to only 0.000255%–0.000285% of summed image loss across orders. These runs primarily test image alignment, with no demonstrated computational savings from selective updates.

The moving target mean starts at the source mean, so loss can increase even under frozen weights. Replaying the same orders with frozen features gave higher step-24 discrepancies than the online runs. This comparison measures the feature objective before the last update. The three orders share images. No TEST or STREAM evaluations occurred.

[Checkpoint table](../results/continual_tta/checkpoints.csv) · [Replay measurements](../results/continual_tta/replay.csv) · [Diagnostics](../results/continual_tta/diagnostics.json) · [Vector figure](../results/continual_tta/alignment.pdf)

## Stage 7. Held-out Hurricane Florence handoff

**The reserve recovered the donor's immediate predictions exactly in all three orders.** The adapted detector improved AP and recall on this held-out sample. Precision at the fixed operating point fell. This experiment uses a known donor from the same event.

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

![Held-out performance](../results/knowledge_transfer/accuracy.png)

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

[Raw results](../results/knowledge_transfer/results.csv) · [Differences](../results/knowledge_transfer/differences.csv) · [Timings](../results/knowledge_transfer/timing.csv) · [Intervals](../results/knowledge_transfer/bootstrap.json) · [Accuracy PDF](../results/knowledge_transfer/accuracy.pdf) · [Gain PDF](../results/knowledge_transfer/gain.pdf) · [Size PDF](../results/knowledge_transfer/size.pdf)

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

![Pooled prefix metrics and paired differences](../results/replacement/cumulative.png)

All three strategies updated on all 12 parents for every seed. The seeded orders vary only the preceding donor adaptation. The replacement stream uses one fixed manifest order, so the conventional predictions repeat exactly. Shading depicts the observed seed range. One short satellite sequence cannot quantify across-flight uncertainty. No radio outages, transfer delay, energy costs or missing frames were simulated.

[Window results](../results/replacement/results.csv) · [Cumulative CSV](../results/replacement/cumulative.csv) · [Differences](../results/replacement/differences.csv) · [Confidence audit](../results/replacement/confidence.csv) · [Line plot PDF](../results/replacement/cumulative.pdf) · [Bar plot PDF](../results/replacement/windows.pdf)

## Current validation direction

Use new, locked acquisition and role manifests for a 32-original multi-donor compatibility study. Compare source-relative and own-relative AP gains on independent future images, with calibration separated from evaluation. The existing 32-image diagnostic supports environmental discrimination in the studied acquisitions. The multi-donor study addresses the separate prediction question.

The [Mission Planner and SITL workflow](experiments/kaho_sitl_v1/README.md#resume-the-camera-stage) records the synchronized camera and detector prerequisites for simulator validation. Report satellite replay, simulator evidence and any future flight results separately. The [consolidated report](results/report/KAHO_validation.pdf) and [verification records](results/report/checks/) cover the retained evidence.
