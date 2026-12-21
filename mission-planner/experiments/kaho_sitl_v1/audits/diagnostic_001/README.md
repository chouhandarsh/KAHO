# KAHO run_001 scientific audit

See [the diagnostic report](REPORT.md) and [measured tables and plots](results/). Code reads the original
split, detector, package files and test archives. Only this audit directory receives new outputs.
The primary archived reference is the complete verified satellite_h1_exact branch of run_001.

## Reproduce

Run from regular Windows PowerShell using the existing Windows scientific Python and the CUDA environment
used by KAHO. The CPU code uses NumPy, Numba and Matplotlib. GPU code imports the unchanged KAHO
YOLO/PyTorch environment and original loading code.

    Set-Location 'D:\IITP\kaho\mission-planner'
    $audit = '.\experiments\kaho_sitl_v1\audits\diagnostic_001'
    $gpu = 'D:\Pytorch\venv\Scripts\python.exe'

    & $gpu -B -u "$audit\gpu_replay.py" --resume
    python -B -u "$audit\verify_geometry.py"
    python -B -u "$audit\audit_stats.py"
    python -B -u "$audit\adaptation_quality.py"
    & $gpu -B -u "$audit\unlabeled_probe.py"
    python -B -u "$audit\probe_analysis.py"
    python -B -u "$audit\iou_profile.py"
    python -B -m unittest discover -s $audit -p 'test_*.py' -v
    python -B "$audit\plots.py"
    python -B "$audit\report.py"

The GPU replay checks the original archive before extracting features or opening new prediction outputs.
Use --resume to keep checked prefix predictions after an interruption. The duration evaluator reads the
fixed run_001 label arrays only after predictions are sealed. The separate target probe opens eight
unlabeled predecision originals per target and writes outputs before associations with TEST AP are computed.

## Interpretation and preservation

- Six TEST grids represent five independent event blocks. Receivers share ranks for a fixed target and donor
  order. Orders reuse the same histories. Use the five event blocks as resampling units and interpret
  all additional confidence intervals as exploratory.
- The score and absolute cutoff are the original locked values. Single-parent deletion and donor omission
  are influence checks. Lowest K and the positive-only policy are diagnostic counterfactuals.
- A separate process was observed rewriting the direct evaluator's progress CSV during the audit.
  The audited score branch is complete and hash-stable. The before/after ledger preserves evidence
  of the observed change without trying to overwrite or repair the original run.
- Any new signal or donor rule needs development data separate from a preregistered test on independent
  unseen events. The old labelled replay supports diagnostics only. No online rule in this audit uses
  ground-truth AP.
