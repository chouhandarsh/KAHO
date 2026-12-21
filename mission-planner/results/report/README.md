# Consolidated KAHO report

[PDF](KAHO_validation.pdf) · [Editable Typst](KAHO_validation.typ) · [LaTeX section](paper_section.tex) · [Verification records](checks/) · [Eight-image archive](../../ARCHIVED_8_IMAGE_EXPERIMENTS.md)

The report presents the matched 32-image environmental similarity results and the measured California–Florence detector, adaptation, transfer, payload and replacement results. The [original Stage 9 report and bundle](../../../results/report/) remain available with their original scope and audit records. This report uses the same measured tables and figures.

## Rebuild

From the Windows workspace run the command below. The script uses the existing Typst 0.15.2 installation in the parent repository’s report environment and checks the PDF for page and text integrity. The legacy measurement tables and figures are copied byte for byte into this directory. [Research verification commands](../../README.md#verify-the-completed-experiments)

```powershell
Set-Location 'D:\IITP\kaho\mission-planner'
python -B .\scripts\build_retained_report.py
```

## Include in the manuscript

Copy `paper_section.tex`, `tables/` and `figures/` into the manuscript root, load `graphicx`, and add `\input{paper_section}`. The paper uses author-year names in the text. Connect them to the bibliography used in the manuscript. The LaTeX was checked as source and through Pandoc on this machine. Use the manuscript’s TeX toolchain for final pagination.
