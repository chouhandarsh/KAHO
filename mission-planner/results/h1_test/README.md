# Reproduce Stage 13

The original experiment repository is the parent of the writable workspace. The scripts read
that repository and write Stage 13 products to this directory. The workspace copy of
`RESULTS.md` preserves the parent file byte for byte before adding Stage 13.

Run from Windows PowerShell with the existing KAHO CUDA environment and the system scientific
Python. The CPU scripts use NumPy, Numba, SciPy, scikit-learn, Pillow, Matplotlib and PyMuPDF. The CUDA
environment uses the original repository's compiled COCO extension and the shared Ultralytics
installation. The path below is the dependency location verified on this machine.

```powershell
Set-Location 'D:\IITP\kaho\mission-planner'
$stage = '.\experiments\kaho_sitl_v1\stage13'
$gpu = 'D:\Pytorch\venv\Scripts\python.exe'
$env:KAHO_YOLO_PACKAGES = 'C:\Users\darsh\AppData\Local\Programs\Python\Python311\Lib\site-packages'
& $gpu -B -u "$stage\gpu.py"
python -B -u "$stage\measure.py"
python -B -u "$stage\analyze.py"
python -B -u "$stage\sensitivity.py"
& $gpu -B -u "$stage\descriptor_checks.py" extract
python -B -u "$stage\descriptor_checks.py" compare
& $gpu -B -u "$stage\cap300.py" predict
python -B -u "$stage\cap300.py" score
& $gpu -B -u "$stage\cap300.py" reference
python -B -u "$stage\figures.py"
python -B -u "$stage\report.py"
```

The GPU command checks the Stage 12 lock and seals `frozen_scores.csv` before inference.
Rerunning it resumes with previously verified fresh-model blocks in `replay_index.csv`.
The measurement command scores the hashed original prediction archives against manifest-checked
labels. The report requires a complete replay and cross-checks every metric against the archived
direct evaluator. Bootstrap files store every paired AP draw, group multiplicities and sampled
order indices. `matches/` stores sorted image indices, scores and packed per-IoU match
assignments. The bit packing runs along the prediction axis and can be reversed with
`numpy.unpackbits(..., axis=1, count=len(scores))`.

AP is stored as a fraction in CSV columns named `ap50` or `ap50_95`. Gains and regrets are in
percentage points. Detection counts use confidence ≥ 0.25 and IoU ≥ 0.50. Blank precision,
recall, or AUROC fields indicate an undefined statistic. All original tile locations and label
hashes are in `tiles.csv`. The PNG and vector PDF figures share data and styling.

[Frozen protocol and execution record](PROTOCOL.md) · [Results](REPORT.md) · [Verification](verification.json)
