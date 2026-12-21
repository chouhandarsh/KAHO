# Reproduce the retirement experiment

Use Python 3.11 in the existing workspace and the packages in
[requirements.txt](requirements.txt). Keep the original Phase 0 directory
and Florence measurement files at their existing paths. The versioned
integration checks exact source and configuration hashes before importing
the Phase 0 engine. The policy runner reads the measured payload sizes
and serialization timing files in place.

From `experiments/kaho_retirement_v1` run the following in a fresh output
directory. The three stages refuse to overwrite earlier evidence.

```powershell
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B src/retirement_run.py develop --out results/reproduction
python -B src/retirement_run.py freeze --out results/reproduction
python -B src/retirement_run.py final --out results/reproduction
python -B src/analysis.py --out results/reproduction
python -B src/retirement_figures.py --out results/reproduction
python -B src/retirement_verify.py --out results/reproduction
python -B src/report_results.py --out results/reproduction --report results/reproduction/RESULTS.md
```

Development checks the original 30 Phase 0 logs and scores, exercises the
policies on a subset of old seeds and validates the unit tests. Freeze
pins the source files, payload evidence, YAML matrix and independent
seeds. Final refuses changed simulator inputs. The final run saves gzip
JSONL event logs, mission rows, landing energy rows and gap intervals.
[Frozen protocol record](results/protocol_lock.json) · [Analytical and reproduction evidence](results/development/) · [Mission data](results/raw/) · [Figures](results/figures/)
