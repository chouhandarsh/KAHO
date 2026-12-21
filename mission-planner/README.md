# KAHO research workspace

The retained results cover environmental similarity in xBD imagery and the California–Florence building-detector handoff pilot. The parent KAHO repository holds the original data, checkpoints, code and experiment output. This workspace holds the reorganized documentation and the Mission Planner validation code.

[Results](RESULTS.md) · [Consolidated PDF](results/report/KAHO_validation.pdf) · [Paper-ready LaTeX](results/report/paper_section.tex) · [Eight-image archive](ARCHIVED_8_IMAGE_EXPERIMENTS.md)

## Evidence and interpretation

| Experiment | Evaluated outcome | Original evidence |
|---|---|---|
| Environmental similarity | 32 originals per group distinguished the California and Florence acquisitions in frozen feature space. | [Matched measurements and bootstrap](../results/similarity/) |
| California building detector | The frozen single-class source checkpoint reproduced its source-validation predictions after reload. | [Training and verification](../results/source_training/) · [Source checkpoint](../checkpoints/source_building.pt) |
| Continual test-time adaptation | Unlabeled Florence images updated the adapters. A frozen-feature replay provides the alignment-loss comparison. | [Adaptation traces](../results/continual_tta/) · [Saved payloads and source statistics](../checkpoints/tta/) |
| Knowledge-transfer fidelity | A separate reserve reconstructed the known donor’s predictions on Florence TEST imagery. | [Predictions, integrity and AP](../results/knowledge_transfer/) |
| Communication overhead | Package size and local processing were measured. Link times use assumed data rates. | [Timing trials](../results/knowledge_transfer/timing.csv) · [Transmission calculations](../results/knowledge_transfer/estimated_network.csv) |
| Replacement and adaptation continuity | The fixed Florence stream compared conventional, KAHO and uninterrupted adaptation. | [Stream results and predictions](../results/replacement/) |

The 32-image comparison measures environmental feature similarity for two acquisitions. **H1 asks whether compatibility predicts a donor’s transfer benefit on a held-out target.** That question remains unresolved after the [archived eight-image comparison](ARCHIVED_8_IMAGE_EXPERIMENTS.md#stage-13-held-out-multi-domain-knowledge-compatibility-validation). The Florence handoff established transfer fidelity for a known donor.

## Verify the completed experiments

Run from Windows PowerShell. The verification reuses the cached data and the original CUDA environment. It extracts frozen features, reloads the California checkpoint, replays the saved alignment diagnostics, and rescores predictions. Commands use scratch space and write new check records to [results/report/checks](results/report/checks/).

```powershell
Set-Location 'D:\IITP\kaho\mission-planner'
$gpu = 'D:\Pytorch\venv\Scripts\python.exe'
& $gpu -B -u .\scripts\verify_retained.py similarity
& $gpu -B -u .\scripts\verify_retained.py detector
& $gpu -B -u .\scripts\verify_retained.py adaptation
& $gpu -B -u .\scripts\verify_retained.py handoff
```

The GPU interpreter uses the pinned VisDrone file, the host Ultralytics location in [configs/03_similarity.yaml](../configs/03_similarity.yaml), and the parent repository’s compiled COCO evaluator. On this host it is Python 3.10.11 with PyTorch 2.14.0+cu132. The [original README](../README.md) contains the historical training and inference commands, source split requirements and adaptation parameters. Run historical regeneration only in an isolated copy of the original repository. See the [report instructions](results/report/README.md) to rebuild the PDF or include the LaTeX section. [Data provenance](../audit/xbd/README.md) · [Original experiment log](../EXPERIMENT_LOG.md)

## Subsequent validation

The [Phase 1 active UAV fleet study](experiments/kaho_active_fleet_v1/README.md)
tests the manuscript's grid, workload, and fleet equations against static synthetic
routes. Its [results](experiments/kaho_active_fleet_v1/RESULTS.md) and raw evidence
are separate from the detector experiments.

For the next 32-image donor study, first audit availability of independent footprint groups for 32 donor ADAPT originals and 32 receiver DESC_B originals per grid. Freeze a new manifest and protocol before scoring unseen target images. Keep source development, calibration and held-out evaluation roles distinct. Record donor eligibility, reused acquisitions and paired AP50–95 gains relative to both the frozen source and the receiver’s own adapter. The archived eight-image threshold was exploratory and used two calibration directions.

For integrated validation, follow the [Mission Planner and local SITL camera workflow](experiments/kaho_sitl_v1/README.md#resume-the-camera-stage). Verify a simulated aircraft’s camera-to-pose alignment and building detector on a development scene before scaling to multiple aircraft. Use synchronized images and actual simulator telemetry for closed-loop evaluation. Report satellite and simulated results with their separate operating conditions.
