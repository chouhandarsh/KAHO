# KAHO report files

Open KAHO_validation.pdf for the six-page study. The editable KAHO_validation.typ uses tables.json and the figures directory. The PDF was compiled with Typst 0.15.2 on Windows. The main report uses Libertinus Serif and Calibri. If your fonts differ, review pagination.

For LaTeX, copy paper_section.tex, tables/ and figures/ into the manuscript root, load graphicx and use `\input{paper_section}`. The file uses author-year names in the text. Connect these to your manuscript bibliography. Each table is also independently usable as a table* float. The PDF is built from Typst. The LaTeX section and tables were checked as source only because a TeX compiler was unavailable.

The ZIP includes summary measurements and per-run CSVs plus scripts. The root README records commands and prior dependencies. The report can be rebuilt in the extracted archive with the included audit.json and measurements. Running the independent verification requires the original local project with its labels, prediction archives and model files. These large inputs are excluded from the ZIP. The report narrative is specific to this frozen run. Revise it if measurements change.

For publication, preserve the distinction between a verified state transfer, the small within-event gain, and the untested donor-ranking hypothesis. The original dataset redistribution terms remain unresolved.
