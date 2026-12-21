# Manuscript and implementation map

The December 18 rendered manuscript in Downloads, `KAHO (13).pdf`, is newer than the December 17 `KAHO_Final_Marked.tex`. The December 14 `KAHO.tex` describes an older synthetic COCO and module-selection design. No results from that design enter this experiment.

| Source | SHA-256 |
|---|---|
| December 18 PDF | `7afbfe9514cace3a221a9f80c462ba150af714ce563c49f93daec440f899582e` |
| Marked TeX | `1b75f8f60e9bacc385d6ac5c2ecf1e68ab64829e6fa32661660fe83fd8fcdced` |
| Earlier TeX | `3cd1bcdc776af2249d73ce1584a96509e3525ef07697de60856030dcea19e383` |

| Manuscript element | Local implementation and evidence |
|---|---|
| K1–K5 and frozen building detector | Existing `scripts/kaho_source.py`, `scripts/kaho_tta.py`, `configs/05_source.yaml` and `configs/06_tta.yaml`. YOLOv8s building class 0, three 16-channel residual branches on backbone layers 4, 6 and 9. The YOLO adaptation port uses predicted-box pooling instead of an RoI head and keeps the base and normalization state frozen. The GPU restore test uses that wrapper, exact payloads and separate model instances. |
| Descriptor, Eqs. 22 and 26–29 | Existing `scripts/11_donors.py`, `scripts/11_compatibility.py` and `scripts/kaho_similarity.py`. This run recomputes joint rankings from the exact cached 896-dimensional bypassed vectors. The Stage 12 validation cutoff is carried forward. |
| Handoff detection claim, Eq. 29a | `h1.py` keeps the target images fixed, independently scores each candidate before adaptation and retains the own row for both receiver histories. It uses an already-generated prediction archive and verifies all selected hashes. `detector_smoke.py` independently repeats a three-donor install on the GPU and compares archived and newly inferred arrays. |
| Own-model term, Eqs. 56–58 | The own descriptor comes from adapter acquisition or source TRAIN as applicable. `analyze.py` isolates the extra positive-DeltaK requirement from the absolute cutoff. This diagnostic does not implement the workload-weighted fleet decision. |
| Stream reset and continuing adaptation | `continue_florence.py` reuses the original Stage 8 routines and records a separate reproduction. The receiver resets the optimizer and alignment state at handoff. |
| G2–G5, G5a–G5b and Eqs. 17–21 | `mission_snapshot.py` computes reference-unit cell effort, time- and energy-limited capacity, reserve split examples and conditional Poisson counts. It adds the requested one-third heuristic as a comparison. It has no calibrated field arrival rates or route energy. |
| G9a and field-first admission, PDF pp. 9 and 12 | The updated rule evaluates a tentative field plan and admits reserves only for positive remaining demand, then reevaluates field and reserve candidates jointly before commitment. The earlier marked Algorithm 1 primarily described per-request selection. The static implementation uses distinct residual cells as the demand ledger, including incumbent schedules and their link interruptions, and does not freeze the tentative field assignments. |
| Eqs. 51–55 and 67–69 | Static fixture engine schedules stated link rate, bytes, waiting and distinct routes, recomputes progress after incumbent interruption, calculates the paper's three potential components, and checks local stability and the global gap by enumeration. The static engine covers own and complete-adapter actions. It has no online partial-mode estimator, vehicle dispatch, trajectory optimizer or calibrated battery data. Fixed, finite candidate routes are declared fixture inputs. |
| Eq. 74, unique house counts | Pending camera capture, calibration and audited independent simulator IDs. The satellite label audit supplies parent-scoped footprint IDs for reconciliation only. |

The user instruction to measure service gaps between the last and first valid survey frames governs future mission runs. The manuscript's analytical readiness intervals remain separate. An armed bit was already set in the existing simulated rover telemetry. The audit only listened. All physical links and flight-control operations were outside the experiment.
