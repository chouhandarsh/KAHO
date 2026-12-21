# KAHO experiment log

## Prior work verified from files

The inventory contains 933 xBD parent records. The existing similarity run used 150 + 150 California originals and 32 Florence descriptors. The saved run log reports mean K of 0.8704 within California and 0.2955 across events for matched 32-image comparisons. The prior run reused the same Florence descriptor set across seeds. This audit read those records without rerunning GPU extraction. See RESULTS.md for the conditional bootstrap analysis. No measured building performance exists in that run.

## Stage 4 design

The first study tests replacement within one Florence acquisition. Its independent unit for splitting is the geographic overlap group. California A and B from the earlier unsupervised diagnostic are pooled for source development only. SOURCE_VAL is for selecting the source detector. All 32 previous Florence descriptor originals remain descriptor-only. Six Florence originals from another acquisition remain outside the experiment. Source and target share no event. Do not tune on Florence VAL if retaining Florence as a test domain in the later H1 study. This pilot does not assign multi-event validation and test targets.

The split seed is 1729. The feasibility checks require eight overlap groups per split and three positive originals per labeled split. These are pilot safeguards chosen here, without a statistical power claim. The split procedure does not resample based on box counts. The 12-parent stream is short and represents a simulated sequence of satellite images. For future stream comparisons, predict each parent before updating on its pixels, with labels visible only to the scorer. Keep the fixed TEST set separate and disable updates during its evaluation.

The initial tile check stopped at Florence 00000160. It shared all-zero quadrants 1 and 3 with 00000276 in TEST. The corrected rule excludes all entirely black RGB tiles without reassigning parents. Blank labeled tiles with retained boxes or blank descriptor tiles cause an error. Four stale California SOURCE_VAL blank tiles and their empty label files from the interrupted run were quarantined in tmp/04_blank. The log includes the partial run.

## Adaptation and payload audit

The local reference at D:/knowledge-handoff/ContinualTTA_ObjectDetection has HEAD aebb6fdd29fa595e89a75c567d859e868cc0ae85 and local modifications. Its untracked tools/adapt_fog.py snapshots trainable tensors before adaptation into initial_adapters.pth and writes the entire adapted state into adapted_model.pth. Neither file supplies the requested adapted-only handoff. No transfer loader exists in the current KAHO scripts. This is a code inspection finding. There has been no transfer trial yet.

The saved encoder.json lists 11 VisDrone labels with no building category. The proposed source model retains the YOLOv8s backbone and learns building detection on TRAIN, selecting the checkpoint on SOURCE_VAL alone. All three independent instances must share that source identity. The raw VisDrone checkpoint cannot serve as a building baseline.

The reference detectron2/modeling/meta_arch/rcnn.py uses pooled global and predicted foreground statistics with source covariance plus diagonal regularization. Its mean update sums deviations divided by ema_gamma. The paper K2 uses a batch mean with a fixed EMA coefficient. The reference frequency weighting reduces to 0.0001 for one active class when enabled. This needs explicit reporting and loss diagnostics. The online evaluator in detectron2/evaluation/evaluator.py uses source discrepancy and moving-average triggers with optional periodic checks. YOLO has no RCNN region head. A future port should define predicted box pooling on pyramid features and record foreground counts, skipped steps and actual parameter changes. Recompute source statistics on the building source split. Keep the compatibility encoder separate.

Per manuscript pages 6 and 7, start from zero residual adapters, freeze detector parameters and normalization buffers, and save current adapter state with acquisition descriptor, timestamp and source identity. Check all keys, shapes, dtypes and values before accepting a payload. Reset receiver alignment statistics and optimizer, retaining shared source statistics. An uninterrupted reference keeps its own history, so subsequent trajectories may differ even with identical immediate predictions. These are implementation requirements for later stages.

Stage 4 completed with 409 parents and 1,614 retained tiles. See RESULTS.md for the split counts. PowerShell marked the preparation pipeline unsuccessful when Tee-Object received Python logging on stderr. A logging-only probe reproduced the false pipeline status with a zero Python exit code. The preparation log ends at completion, and independent verification of the saved artifacts passed all six tests in 46.834 seconds.

## Stage 5. Source training completed

Ran scripts/05_source.py on the RTX 5050 Laptop GPU with PyTorch 2.14.0+cu132, seed 1729 and 6,056,259 trainable parameters. Source training used 1,030 California tiles. No Florence imagery or annotations were loaded for this stage. Epochs 8, 10, 12 and 14 failed to exceed the selected epoch 6 COCO AP50-95 of 0.2851919324. The sum of measured epoch intervals was 255.30 seconds, excluding initial data loading and final verification. Peak PyTorch allocated GPU memory was 1,846.0 MiB.

All four metric unit tests passed. Strict source reload reproduced every validation prediction array and all scores exactly. The shared source checkpoint checkpoints/source_building.pt is 44,750,657 bytes, including its metadata. SHA-256 verified separately with Get-FileHash was 18d02b0ab323a887bf497f8c7e248f592132b37f6191aedd98df35c801e3062b. This is the source file size. Adapted checkpoint and payload sizes remain unmeasured. See RESULTS.md for metrics and README.md for commands.

## Stage 6. Adaptation and serialization

The GPU source statistics and zero-residual checks passed. Three single-pass donor runs created nine packages under checkpoints/tta. The six intermediate packages and three final packages all passed strict round trips. Exact parent and quadrant provenance is in results/continual_tta/steps_1729.csv, steps_2718.csv and steps_31415.csv. The summary records measured file sizes, SHA-256 digests and contributing windows. Three tests passed for shared-covariance KL, corrupt payload rejection and strict state comparison. The diagnostic script independently reconstructed every checkpoint descriptor and checked all file digests.

Unexpected behavior included 72/72 updates and 72/72 clipped gradient norms. Frozen replay diagnosed increasing discrepancy even without updates. Results and caveats are in RESULTS.md. No parameters were retuned. Use step 24 for the primary handoff comparison and keep the two earlier checkpoints for age analyses. Future uninterrupted comparisons must replay the original donor stream to reconstruct local optimization history. Reloading a package alone resets that history.

## Stage 7. Immediate handoff completed

RTX 5050 Laptop GPU, PyTorch 2.14.0+cu132, deterministic algorithms enabled. Three independent models per seed, twelve evaluations, no STREAM access. All replay logs matched. All 7,813 donor predictions across the three runs matched C-after exactly, and all 282 source tile arrays matched C-before. The source and adapted detectors differed on 70 tiles per order. No serialization repair was required for these Stage 6 packages. Independent rescoring of the 12 saved prediction sets and three artifact tests passed. See RESULTS.md for absolute changes, paired bootstrap uncertainty and processing-time variability. The operating point traded some precision for recall.

No thresholds were changed after scoring. No multi-domain donor choice or continuous stream comparison has been evaluated yet. For the next comparison use disjoint STREAM images and score each parent before updating. Preserve B's optimizer and EMA history by replaying its exact Stage 6 order. Reset those statistics for each replacement.

## Stage 8. Replacement stream completed

The initial execution stopped at the first backward pass. The inference-mode YOLO decode grid could not be saved by autograd. The traceback is in results/replacement/inference_cache_failure.log. Added a no-gradient prediction path for online use and retained the inference-mode wrapper for frozen evaluations. Restarted all strategies from fresh instances. No settings were tuned from stream scores.

The successful RTX 5050 run recorded 108 parent predictions followed by 108 updates across three arms, three donor orders and 12 parents. First-parent KAHO predictions matched uninterrupted predictions exactly. Subsequent predictions diverged with reset local history. Two artifact tests passed, including order and initialization checks, conventional reproducibility, immediate equivalence and cumulative count consistency. Subthreshold scores explain nonzero AP in the absence of detections at 0.25. No thresholds were changed. See RESULTS.md for pooled and late-window outcomes and README.md for reproduction commands.

## Stage 9. Report assembly and audit

Recomputed 67 metric rows from archived predictions using the shared evaluator and hashed labels. Checked split separation, source and nine payload digests, exact fixed-trial predictions, confidence interval percentiles and timing medians. Built a six-page PDF and eight LaTeX tables. Inspected the rendered PDF pages. The LaTeX manuscript fragment is a separate source deliverable and was not compiled. No new target tuning, adaptation, inference or H1 analysis occurred in this stage.

## Stage 10. Eligibility only

Reverified all 933 pairs and prior assignments. Proposed eight grids across seven fresh events, separating Harvey using an exploratory latitude gap. Midwest flooding and Santa Rosa wildfire are proposed validation targets. No labeled metrics were evaluated. The metadata-only allocation was unchanged when the eligibility pass was repeated to quantify the AP100 density limit. All 32 roles cleared the pilot minimums and both audit tests passed. Source and previous Florence target remain excluded. See RESULTS.md for the density, dependency and calibration limits. Await approval before adopting the manifest or computing adaptation features.

## Stage 11. Eight-grid donor runs complete

Locked the approved 455-parent manifest, SHA-256 1d33a4fbb12f897ce5296b5471c1ee4977ad5543db4b5ae3afa05aadf84f019b. Trained on ADAPT only using Stage 6 settings and order seeds. Saved 24 primary and 48 intermediate payloads. Rechecked all hashes, contributor windows, frozen state and strict restores. A fresh pass reproduced all 128 h0 vectors. Nine split, matrix, provenance, descriptor and equation tests passed. Primary scores repeat across orders because every update was accepted. Investigated low Matthew scores and descriptor sensitivity using only unlabeled data. No threshold, variance floor or temperature tuning was performed. See RESULTS.md and results/h1 for measurements. The Stage 9 report remains the historical single-event report.

## Stage 12. Validation and calibration boundary

Completed 38 frozen evaluations on 190 validation tiles with 2,577 labels. No test grid contributed a donor, target image or calibration score in Stage 12. The threshold rule used the validation median distance without fitting labels. Both switching signs reversed relative to source comparisons on average. All eight bootstrap intervals include zero. Three validation tests passed. The locked Stage 13 protocol SHA-256 is a4bb82ebe9ba8490774d263283ff2c099a8b68dfea4b39ebf391e2967cef2063. No held-out detection evaluation started.
