# KAHO Stage 2a — xBD input audit

The [official xView2 downloads](https://xview2.org/download) used here are the Challenge test set and Geotransforms. The archive is the labelled release. The local file ends in `.tar` and its bytes are gzip-compressed. Compare the SHA-1 hashes to the portal and the image archive SHA-256 to [TorchGeo's xBD loader](https://github.com/torchgeo/torchgeo/blob/main/torchgeo/datasets/xbd.py). The geotransform SHA-256 is a local reproducibility pin. The original inputs are unchanged in Downloads. Extracted files are under `data/raw/xbd`. The raster targets are redundant for polygon-based building detection and were skipped.

## Reproduce the audit

Use Python 3.11.9 with PyYAML 6.0.2 and Pillow 12.3.0 from the default interpreter for the inventory. The GPU environment is separate. From PowerShell run

```powershell
Set-Location 'D:\IITP\kaho'
python -B .\scripts\02_inventory.py
Get-Content .\audit\xbd\summary.json
Import-Csv .\audit\xbd\events.csv | Format-Table
```

Exit code 2 means the input audit found a sample-size or duplicate warning. An exception indicates a file, integrity or metadata failure. The script creates no experimental splits. It checks the dimensions and decoded RGB content of every original, verifies event and disaster type across each pair and records the envelope of the two footprints. The offset field measures differences between corresponding geotransform corners in post-image pixels. It does not measure true image registration error.

## Interpreting the inventory

* `parents.csv` records paired files, pixel hashes, acquisition IDs, dates and geographic bounds. Each row is one original location before spatial grouping. Two neighboring rows may still overlap.
* `events.csv` groups by the release's event and type fields. A catalog ID identifies an acquisition. Defining independent regions requires further spatial checks.
* `summary.json` records counts and potential duplicates. Shared hashes across parent IDs would require investigation before any assignment.

The necessary lower bound assumes one distinct parent per descriptor observation. At least two parents are needed in ADAPT and two more in DESC_B for Eq. K7. Even allocating just one each to VAL and TEST requires six. That bound only detects impossibility. It does not justify reporting mAP from one image. Guatemala Volcano has five parents, even before region separation.

The archive name is the original competition split. A pilot that reserves source-only events and makes fresh disjoint splits inside this archive would be a separate research protocol. Its results could not be reported as official xView2 challenge performance. No detection results or H1 verdict exist yet.
