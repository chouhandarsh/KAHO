# KAHO | Experimental validation

[Consolidated report](results/report/KAHO_validation.pdf) | [Paper section](results/report/paper_section.tex) | [Research archive](results/report/KAHO_research_bundle.zip)

Stages 3 through 8 appear in chronological order below. Earlier status statements describe the stage when recorded. Stage 9 summarizes the completed single-event pilot.

The first experiment asks whether the frozen representation places two separate samples from Southern California closer to each other than to Hurricane Florence. Florence is the main target. See [the measured results](RESULTS.md).

## What ran

1. The input audit verified both downloaded archives, recorded the original labels, and hashed the decoded pixels. Its stop for Guatemala Volcano still applies to the proposed multi-event transfer protocol. The two-event study uses only `socal-fire` and `hurricane-florence`.
2. The [configuration](configs/03_similarity.yaml) fixes the source and target catalog IDs, partition seed, panel seeds, backbone, pooling, variance floor and diagnostic temperature. JSON syntax permits this YAML 1.2 configuration to be read with the standard library.
3. We selected one acquisition per event. The larger Florence acquisition has 102 original pairs. Six images from a separate Florence acquisition remain outside the study. Only post-disaster RGB images enter the encoder. Annotation files supply acquisition metadata only. No polygons, object counts, damage grades or model predictions enter these comparisons.
4. Each pre/post pair stays together. Positive-area intersections of the two-date bounding envelopes define connected groups. The partitioner shuffles the groups with seed 20261218 and accepts the first permutation with boundaries at 150 and 300. The 7 remaining California parents stay unused. Selecting by group limits geographic leakage. The sampling design is conditional on the group sizes.
5. The target descriptor contains 32 randomly selected Florence parents whose footprints intersect no other parent in the selected acquisition. It stays fixed across comparisons. Seventy other parents from this acquisition remain reserved. The file [manifest.csv](results/similarity/manifest.csv) lists all 933 parent IDs and roles. The California A and B labels are diagnostic partitions of a prospective source pool. The four-way transfer partitions have not been established. Any later detector training must be restricted to approved source images, with no Florence exposure.
6. Each RGB original is divided into four non-overlapping 512 by 512 quadrants. Values are scaled by 1/255, with no resizing or augmentation. The pinned YOLOv8s backbone runs in FP32 evaluation mode with frozen parameters and normalization statistics. We spatially average backbone outputs 4, 6 and 9 at strides 8, 16 and 32, concatenate 128, 256 and 512 channels, and average across quadrants. K6 therefore yields one 896-dimensional vector per original. The multiscale representation retains fine and coarse information that could be used by the later adaptation method.
7. K7 uses population variance. Equation 22 floors each variance at 0.000001. Equations 26a and 27 use the mean of two directional Gaussian KL divergences and K = exp(−D/896). Setting τ equal to dimension is a diagnostic convention. No threshold, tuning or evaluation of handoff decisions took place.
8. For each seed, draw 32 distinct overlap groups without replacement from each California arm and sample one original per group. Remove those groups before the next seed. Average the three within-California scores and six cross-event scores separately. The paired contrast is the former minus the latter. Resample three panel indices with replacement and resample parent images within each selected panel. Reuse the same resampled Florence observations in every comparison within a replicate and the same resampled California arms within each paired contrast. Duplicate panel indices reuse the same resampled panel. Report the 2.5th and 97.5th percentiles of 2,000 replicates. Inference is conditional on these acquisitions. Only three source panels are available.

## Code and data provenance

- [xView2](https://xview2.org/download) supplied the labelled Challenge test archive and Geotransforms. See the [input audit](audit/xbd/README.md) for names and integrity checks. The original challenge split is being used for an independent research pilot. Its public benchmark protocol does not apply to these numbers. [CMU SEI](https://www.sei.cmu.edu/projects/xview-2-challenge/) confirms a Creative Commons license. The precise portal conditions have not been independently verified. Do not infer redistribution rights from this repository.
- [VisDrone YOLOv8s](https://huggingface.co/dronefreak/visdrone-yolov8s) is a third-party aerial detection checkpoint. Its [published SHA-256](https://huggingface.co/dronefreak/visdrone-yolov8s/blob/main/best.pt) matches the cached file. The model card specifies AGPL-3.0. The code uses [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v8/yolov8.yaml). No model weights or raw images are included in the report.
- The [Yoo et al. reference implementation](https://github.com/natureyoo/ContinualTTA_ObjectDetection) was located locally at `D:/knowledge-handoff/ContinualTTA_ObjectDetection`. This diagnostic uses a one-stage YOLO backbone in place of the two-stage Detectron2 model. No adaptation code, source-alignment statistics or existing experimental outputs from that repository were used. K1–K5 and Eqs. 29a and 56–57 remain future work. A YOLO port would require an explicit definition of object features and foreground selection for the alignment loss, as YOLO has no RoI head.

## Exact local commands

Run from PowerShell. The input files remain in the user's Downloads directory. The environment preflight includes public URL probes that failed in the restricted shell. The cached checkpoint permits offline inference.

```powershell
Set-Location 'D:\IITP\kaho'
$gpuPython = 'D:\Pytorch\venv\Scripts\python.exe'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MPLCONFIGDIR = "$PWD\.cache\matplotlib"
& $gpuPython -B .\scripts\01_preflight.py --offline
python -B .\scripts\02_inventory.py
Get-Content .\audit\xbd\summary.json
```

For these exact archives the inventory exits with code 2 because the Guatemala event contains only five pairs. Confirm the warning is limited to Guatemala and no shared pixel groups are present. The separate two-event diagnostic follows.

```powershell
& $gpuPython -B -m unittest discover -s tests -v
& $gpuPython -B .\scripts\03_similarity.py
& $gpuPython -B .\scripts\03_similarity.py --verify-cache
```

The GPU interpreter uses Python 3.10.11, PyTorch 2.14.0+cu132, TorchVision 0.29.0+cu132, NumPy 2.2.6, Pillow 12.3.0 and Matplotlib 3.10.9. For this host the configuration appends a secondary local library location for Ultralytics 8.4.233, OpenCV 5.0.0 and PyYAML 6.0.2. On another machine install compatible packages in one environment, clear `extra_library_dir` and update the checkpoint and input paths. The script requires the pinned checksum, refuses manifest changes, and validates the feature-cache key against preprocessing and input hashes.

## Stage 4. Building transfer pilot preparation

Run from the repository root in PowerShell after the inventory and similarity stages. Use the default CPU Python 3.11.9 with NumPy 2.3.5, Pillow 12.3.0 and Shapely 2.1.2 for this stage. The earlier GPU environment lacks Shapely.

```powershell
Set-Location D:\IITP\kaho
python -B scripts/04_transfer_splits.py
python -B -m unittest discover -s tests -v
Get-Content results/transfer/splits/summary.json
```

The [configuration](configs/04_transfer.yaml) uses JSON syntax valid in YAML. See [experiment log](EXPERIMENT_LOG.md) for the design and adaptation audit. The generated [parents](results/transfer/splits/parents.csv), [tiles](results/transfer/splits/tiles.csv) and [exclusions](results/transfer/splits/excluded.csv) pin the assignments. A changed manifest stops the run. Use the tile manifest to select files under data/transfer. The new data tests require the generated files. Preserve the raw xBD data and earlier similarity manifest.

All splits use post-disaster imagery. The script checks pre/post paths, hashes and overlap bounds from the prior inventory, rehashes selected post RGB pixels, then checks retained tile RGB hashes across splits. It keeps connected components of intersecting envelopes intact. It samples whole groups in seeded order subject to exact parent counts before converting boxes. This prevents overlap under supplied coordinates but does not rule out correlations between nearby locations. The four native 512-pixel quadrants follow row-major order. Completely black tiles are excluded. All other backgrounds stay in the dataset.

For labeled splits only, intersect each building polygon with each quadrant before computing axis-aligned bounds. Repair invalid geometry with Shapely. Drop fragments with either side under two pixels. Output class 0 and normalized center coordinates, width and height. A boundary building can have multiple boxes. These are tile-level targets, including damaged footprints that may lack visible structures. Test and stream labels are prepared for scoring only. No label files are generated for ADAPT or DESC_B.

## Stage 5. Train and verify the California source model

Use the GPU Python from Stage 3, with the same pinned VisDrone file and extra library location in configs/03_similarity.yaml. The loader is shared with the earlier encoder. Install the COCO evaluator locally from the project root. Stage 4 must have completed. The trainer refuses to overwrite an existing checkpoint or history. Use a clean output directory and checkpoint location for a new training run. To check a completed run, skip the training command and use the verification command below.

```powershell
Set-Location D:\IITP\kaho
$gpuPython = 'D:\Pytorch\venv\Scripts\python.exe'
& $gpuPython -m pip install --target .cache/metrics --no-deps --only-binary=:all: pycocotools==2.0.11
& $gpuPython -B -m unittest discover -s tests -p test_source_metrics.py -v
New-Item -ItemType Directory -Force results/source_training | Out-Null
& $gpuPython -B -u scripts/05_source.py 2>&1 | Tee-Object results/source_training/train.log
if ($LASTEXITCODE -ne 0) { throw 'Source training failed' }
```

Verify an existing checkpoint and generate the measured curves with

```powershell
$gpuPython = 'D:\Pytorch\venv\Scripts\python.exe'
& $gpuPython -B -u scripts/05_source.py --verify
& $gpuPython -B scripts/05_plot.py
```

The [training configuration](configs/05_source.yaml) pins the tile manifest digest. Training reads only TRAIN and SOURCE_VAL pixels and label files. The model is rebuilt from the VisDrone YOLOv8s architecture with one class. Only the three final class predictors (six weight/bias tensors) start fresh. Every other state key must match. Layers 0 through 9 use frozen weights and evaluation-mode batch normalization. The neck and detection head train, except for the fixed distribution focal loss projection. Source BatchNorm buffers in the trained layers are included in the saved state.

The custom PyTorch loop uses Ultralytics detection loss with box, classification and DFL gains of 7.5, 0.5 and 1.5. Each epoch visits every training tile once in seeded random order, including empty backgrounds. Images are native 512-pixel RGB divided by 255. Each batch receives independent horizontal and vertical flip decisions with probability 0.5 each and a brightness multiplier uniform from 0.85 to 1.15. AdamW uses one parameter group, gradient norm clipping at 10, one warmup epoch and cosine decay to 10% of peak. Training and evaluation use FP32 and deterministic PyTorch algorithms. No validation augmentation is applied.

Every second epoch, COCOeval scores single-class building detections in tile coordinates with all areas and 100 detections per tile. Inference applies a 0.001 score floor, 0.70 NMS IoU and clipping to tile edges. Precision and recall use COCO matches at IoU 0.50 and score at least 0.25 pooled across tiles. AP integrates ranked detections above the score floor. Select maximum AP50-95 with earliest tie, stopping after four consecutive checks without improvement or 16 epochs. No threshold tuning occurs. This is a source validation estimate selected on the same split. It cannot estimate flood-domain transfer.

The [checkpoint](checkpoints/source_building.pt) contains the source state dictionary, configuration, selected epoch and metrics. It excludes optimizer state. The [verification record](results/source_training/verified.json) is produced only after strict reloading into a fresh model, comparison of frozen backbone tensors against VisDrone and exact reproduction of all saved validation boxes, scores, classes and metrics. Prediction arrays in best_predictions.npz follow SOURCE_VAL manifest order and contain x1, y1, x2, y2, confidence and class. The source checkpoint is a shared initialization for the later handoff study.

## Stage 6. Continual adaptation and payload verification

Use the same GPU Python and Stage 5 dependencies from the project root. The reference pass uses TRAIN and ADAPT only. To reproduce from scratch, first archive the entire results/continual_tta and checkpoints/tta directories outside the run paths. The adaptation script refuses an existing summary. Keep the original Stage 5 source checkpoint. A separately trained source requires a separate run and a new verified source digest in configs/06_tta.yaml.

```powershell
Set-Location D:\IITP\kaho
$gpuPython = 'D:\Pytorch\venv\Scripts\python.exe'
New-Item -ItemType Directory -Force results/continual_tta | Out-Null
& $gpuPython -B -u scripts/06_reference.py 2>&1 | Tee-Object results/continual_tta/reference.log
if ($LASTEXITCODE) { throw 'Reference failed' }
& $gpuPython -B -u scripts/06_adapt.py 2>&1 | Tee-Object results/continual_tta/adapt.log
if ($LASTEXITCODE) { throw 'Adaptation failed' }
```

Run these checks against the existing or regenerated outputs.

```powershell
$gpuPython = 'D:\Pytorch\venv\Scripts\python.exe'
& $gpuPython -B scripts/06_diagnose.py
& $gpuPython -B -m unittest discover -s tests -p test_tta.py -v
python -B scripts/06_plot.py
```

### Implementation and deviations

The [configuration](configs/06_tta.yaml) and [PyTorch port](scripts/kaho_tta.py) implement the manuscript's K1–K5 with YOLO-specific design choices. This pilot does not replicate the original Detectron2 benchmark. The local reference files and revision are recorded in EXPERIMENT_LOG.md. The source detector stays in evaluation mode including all batch normalization. Gradients are enabled for updates. A 1x1 convolution to 16 channels, ReLU and zero-initialized 1x1 output convolution form a parallel residual branch on the output of each of layers 4, 6 and 9. The shared initialization seed is 1729. Only the 29,616 branch parameters are optimized.

K2 uses a batch mean update with rho = 4/128 for each observed feature type. One batch is one parent, four tiles in fixed order. Each seed independently permutes the same 24 parents once. The source mean initializes the running mean. Missing foreground leaves its mean unchanged and contributes zero loss. The source pass loads TRAIN via the existing data loader and ignores its labels. Fit full sample covariance separately for the three pooled backbone scales and one object representation, with diagonal ridge max(covariance)/30. K3 uses half the squared Mahalanobis distance under that shared regularized covariance. Running means are detached between steps. The reported pre-update loss includes the current image.

YOLO has no region proposal head. For K4 use detached predicted boxes after score filtering at 0.5 and NMS at 0.70 with at most 100 per tile. Average differentiable layer 4 features inside each rectangle rounded outward at stride 8. The object EMA uses the same fixed rho, differing from the reference implementation's count-dependent sum. The reference frequency weighting for one active class is (log(1)+0.01)^2 = 0.0001. No class rebalancing was introduced. K5 uses SGD with learning rate 0.001, momentum 0.9, no weight decay and global gradient norm cap 1. No optimizer history is transferred.

The source discrepancy reference is the mean of sequential EMA discrepancies over the 254 TRAIN parents with all four retained tiles, in manifest order. All 1,030 tiles contribute to reference feature statistics. The gate updates if image loss exceeds 2 × 1.1 × reference or its ratio to the previous loss EMA plus 1e-7 exceeds 1.05. Loss EMA starts at zero and decays by 0.99. Evaluate both triggers every parent without the optional periodic force or pause schedule. These are pilot choices without target-domain tuning.

The bypassed encoder yields one 896-dimensional vector per original using the same quadrant pooling as Stage 3. Source vectors are stored with the shared statistics. Step logs record all images and actual update flags. At steps 8, 16 and 24 the acquisition descriptor uses population mean and variance of the last eight updated originals, with a minimum of two. Each .kaho file contains all 12 adapter tensors, both FP64 descriptor vectors, parent IDs, seed, step, schema, configuration and source fingerprints, and wall-clock capture time in nanoseconds. An eight-byte total length and 32-byte SHA-256 digest precede serialized data. The timestamp changes on rerun. The digest detects corruption and does not authenticate a sender.

The donor is rebuilt from the source for each seed. A separate source instance is reused to test strict restoration across all nine packages. Each restore replaces all adapter tensors. Checks include shape, dtype, finiteness, missing and extra keys, exact equality of registered state, and unchanged base parameters and persistent buffers. Dynamic YOLO inference caches are outside the state dictionary. Fresh independent reserve inference and held-out accuracy are separate Stage 7 checks. The diagnostics use cached bypassed features to replay the same image loss with fixed weights. This is a post-run diagnostic and does not select hyperparameters.

## Stage 7. Fixed handoff experiment

Use the verified Stage 5 and 6 artifacts. The evaluation script refuses an existing summary. To regenerate the run, first preserve results/knowledge_transfer elsewhere. The remaining commands can be used directly on completed outputs.

```powershell
Set-Location D:\IITP\kaho
$gpuPython = 'D:\Pytorch\venv\Scripts\python.exe'
New-Item -ItemType Directory -Force results/knowledge_transfer | Out-Null
& $gpuPython -B -u scripts/07_transfer.py 2>&1 | Tee-Object results/knowledge_transfer/run.log
if ($LASTEXITCODE) { throw 'Handoff failed' }
& $gpuPython -B scripts/07_bootstrap.py
if ($LASTEXITCODE) { throw 'Score verification failed' }
python -B scripts/07_plot.py
python -B -m unittest discover -s tests -p test_handoff.py -v
```

The [fixed study settings](configs/07_transfer.yaml) use the last scheduled checkpoint. Stage 5 controls FP32 evaluation, native RGB preprocessing, batch size eight and COCO thresholds. Stage 6 controls adaptation. Each seed creates three independent model instances with the identical source. A remains unchanged. B replays the recorded ADAPT order, verifying step diagnostics and the saved donor adapter tensors. C is scored twice, first at zero residual and then after strict restoration from the Stage 6 package. No C optimizer is created. Predictions are frozen and scored on TEST alone. Do not adjust settings using these outputs. STREAM remains reserved.

The checks files record ordered prediction comparisons. Coordinate and score differences are elementwise for equal-shaped arrays. The source versus donor diagnostic is order-sensitive and cannot measure localization error when detections change rank. The script rejects mismatched counts or entries in the two equivalence comparisons. Arrays in each NPZ follow test_order.csv, with xyxy, score and class. CSV metrics are fractions and difference columns ending in _pp are percentage points.

Bootstrap verification re-scores every prediction archive with COCOeval. It caches within-tile matches, resamples whole geographic groups including every tile, and recomputes pooled 101-point AP from ranked detections with multiplicities. The same group draw is used for both arms and all seeds in each replicate. Orders are resampled with replacement and the mean paired gain is saved. The routine checks the original AP and a duplicated sample against direct COCOeval. It applies only to this single-class, all-area evaluation without ignored boxes. This supplementary analysis was added during the run.

Timing uses performance-counter wall time with CUDA synchronization on both sides. One warm-up per seed precedes ten measured cycles, after the accuracy checks. Encoding uses the live GPU donor and existing CPU descriptor. Decoding uses the verified saved payload bytes. Strict restoration repeats on the resident reserve and includes value checks. The full state is serialized in memory and decoded to a CPU dictionary solely for size and processing benchmarks. Network estimates use 8 × bytes / decimal bits per second without transport overhead, latency, loss or retries.

## Stage 8. Predict before updating on the replacement stream

Run from the project root with Stage 5 and Stage 6 inputs. The script reuses the Stage 7 replay routine. Preserve the existing results/replacement directory elsewhere before a new run. For the completed run you can skip inference and use the second command block.

```powershell
Set-Location D:\IITP\kaho
$gpuPython = 'D:\Pytorch\venv\Scripts\python.exe'
New-Item -ItemType Directory -Force results/replacement | Out-Null
& $gpuPython -B -u scripts/08_stream.py 2>&1 | Tee-Object results/replacement/run.log
if ($LASTEXITCODE) { throw 'Replacement run failed' }
```

Optional rescoring reads the saved prediction arrays and STREAM labels. The plotting, confidence checks and tests can also run directly on the saved outputs.

```powershell
D:\Pytorch\venv\Scripts\python.exe -B scripts/08_stream.py --rescore
python -B scripts/08_confidence.py
python -B scripts/08_plot.py
python -B -m unittest discover -s tests -p test_replacement.py -v
```

The [configuration](configs/08_stream.yaml) fixes the parent windows and manifest order. No TEST, VAL or DESC_B images are read. The 24 ADAPT parents reproduce the donor's original updates. Conventional starts from the California model with zero residual. KAHO restores only the associated step-24 payload. Both replacements reset alignment means, loss history and optimizer. Uninterrupted keeps the live replayed donor with its momentum and moving statistics. Three networks use independent tensor storage. The script checks equality of all donor and reserve state entries at handoff and frozen base entries after the stream.

For each parent all three arms predict the full retained tile batch before any arm updates. The fourth parent has two retained tiles. Keep the Stage 6 EMA coefficient fixed even on this smaller batch. Scoring passes use torch.no_grad so cached YOLO grids can be reused in subsequent gradient-enabled forwards. Model updates see only image pixels. The scorer consumes labels after all streams have completed. Per-tile arrays follow order.csv. Each prefix and window uses a fresh pooled COCO evaluation of its original predictions. Means are computed across runs after pooling within each run. Inputs, score thresholds and NMS settings match Stage 7. Undefined precision when detections equal zero is stored as zero by the shared scorer. Interpret those cells as unavailable. confidence.csv marks these parents explicitly.

## Stage 9. Report and measurement verification

The [six-page report](results/report/KAHO_validation.pdf) consolidates the source, adaptation, fixed handoff and stream experiments. To verify measurements from local archived predictions and rebuild the report from the repository root, run

```powershell
Set-Location D:\IITP\kaho
D:\Pytorch\venv\Scripts\python.exe -B scripts/09_verify.py
if ($LASTEXITCODE) { throw 'Verification failed' }
python -m pip install --target .cache/report typst==0.15.2 pymupdf==1.28.2 numpy==2.3.5
python -B scripts/09_report.py
if ($LASTEXITCODE) { throw 'Report failed' }
python -B scripts/09_package.py
```

The report build uses the CPU Python 3.11 environment. The independent verification needs the GPU environment libraries from Stage 5 but performs no new training. The archive includes the previously completed audit record for rebuilding the report without the original local measurements in NPZ format. See [report instructions](results/report/README.md) for the separate LaTeX and Typst sources.

## Stage 10. Proposed H1 splits and eligibility

Run with the Stage 4 CPU Python environment from the repository root.

```powershell
Set-Location D:\IITP\kaho
python -B scripts/10_inventory.py
if ($LASTEXITCODE) { throw 'Inventory changed' }
python -B scripts/10_eligibility.py
if ($LASTEXITCODE) { throw 'Review the H1 feasibility failure' }
python -B -m unittest discover -s tests -p test_h1_audit.py -v
```

Stage 10 uses configs/10_audit.yaml and the existing Stage 4 pilot minimums of eight footprint groups per role and three positive parents per labeled role. The inventory script replays paired metadata, geotransform and RGB checks and records nonblank quadrant hashes. The feasibility script checks prior exposure, derives candidate grids from catalog IDs and the Harvey latitude boundary, and shuffles intact groups using seed 1729 plus a stable domain digest. Select eight complete singletons each for ADAPT and DESC_B, then allocate remaining shuffled groups alternately to VAL and TEST. The proposed assignments are written before counting labeled boxes. The geometric ceiling sums min(box count, 100) per tile and divides by the total label count. The script returns exit code 2 for insufficient proposed grids or roles. It does not alter the Stage 4 manifests or materialize training tiles. Results are under results/h1_audit and excluded from the Stage 9 archive.

## Stage 11. Locked donor acquisition and diagnostic matrices

Run after Stages 5, 6 and 10. The Stage 10 proposal is preserved as history. Stage 11 verifies the SHA-256 pins in configs/11_h1.yaml, then copies its approved bytes to results/h1/locked_parents.csv. The donor script refuses to overwrite a completed run. Preserve both results/h1 and checkpoints/h1 before rerunning training. To check existing outputs, skip the donor command block.

```powershell
Set-Location D:\IITP\kaho
New-Item -ItemType Directory -Force results/h1 | Out-Null
D:\Pytorch\venv\Scripts\python.exe -B -u scripts/11_donors.py 2>&1 | Tee-Object results/h1/donors.log
if ($LASTEXITCODE) { throw 'Donor run failed' }
```

```powershell
Set-Location D:\IITP\kaho
$gpuPython = 'D:\Pytorch\venv\Scripts\python.exe'
& $gpuPython -B -u scripts/11_compatibility.py
if ($LASTEXITCODE) { throw 'Compatibility checks failed' }
& $gpuPython -B -u scripts/11_diagnose.py
if ($LASTEXITCODE) { throw 'Diagnostic replay failed' }
python -B scripts/11_plot.py
python -B -m unittest discover -s tests -p "test_h1*.py" -v
python -B -m unittest discover -s tests -p test_similarity.py -v
```

The Stage 6 source statistics and adapter initialization are shared. For each donor and seed, reset all adapter weights, EMA state and optimizer. Shuffle eight complete ADAPT parents with NumPy default_rng in locked row order. Each update uses four quadrants in row-major order. Use only the eight separate DESC_B parents to estimate each receiver distribution. RGB hashes are checked against Stage 10. Each saved descriptor is checked against the recorded update contributors. Timestamped package digests vary on regeneration. Use the stored checkpoint table and hashes for subsequent evaluation.

The step-8 table includes 8 own and 56 external cells per seed, with donor rows and target columns. The seed-specific matrices and arithmetic means are under results/h1. Diagnostic K uses the Stage 3 temperature without fitting. The control in descriptor_only_D.csv uses the same target samples on both axes. The diagnostic script checks cached features by a fresh GPU pass, replays Matthew and reports the range from 16 separate single-parent deletions per cell. No deletion changes the primary scores. The log-scale heatmaps use unrounded values from CSV. Later studies must retain the original donor and target roles.

## Stage 12. Validation only and protocol lock

Use the Stage 4 CPU interpreter and Stage 5 GPU interpreter. The locked run is preserved under results/h1_validation. Use a separate working copy for reproduction. The evaluator refuses to overwrite a completed evaluation. Commands assume the Stage 11 artifacts and raw xBD files are present.

```powershell
Set-Location D:\IITP\kaho
$gpuPython = 'D:\Pytorch\venv\Scripts\python.exe'
New-Item -ItemType Directory -Force results/h1_validation | Out-Null
python -B -u scripts/12_prepare.py
if ($LASTEXITCODE) { throw 'Validation preparation failed' }
& $gpuPython -B -u scripts/12_evaluate.py 2>&1 | Tee-Object results/h1_validation/evaluate.log
if ($LASTEXITCODE) { throw 'Validation inference failed' }
python -B scripts/12_analysis.py
if ($LASTEXITCODE) { throw 'Validation analysis failed' }
& $gpuPython -B -u scripts/12_bootstrap.py
if ($LASTEXITCODE) { throw 'Validation bootstrap failed' }
python -B scripts/12_plot.py
python -B -m unittest discover -s tests -p test_h1_validation.py -v
```

Only Midwest and Santa Rosa VAL pixels and labels are prepared, using the Stage 4 polygon procedure. The validator filters the shared cached descriptors to those events' ADAPT and DESC_B IDs. It decodes only their packages. Each target has one source evaluation plus 18 frozen adapter evaluations. Raw rows use AP fractions and percentage-point gain columns. Reproduction uses the Stage 7 pooled AP bootstrap with 2,000 draws and seed 12017. All primary rescores are checked against the original COCO evaluation. The [protocol](results/h1_validation/PROTOCOL.md) and [SHA-256 lock](results/h1_validation/protocol_lock.json) specify the planned held-out analysis. Check hashes before inference. The original Stage 9 report covers the earlier single-event study only.
