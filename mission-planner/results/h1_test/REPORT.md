# Stage 13 held-out knowledge compatibility validation

**H1 is inconclusive.** Higher symmetric KL compatibility did not reliably rank donors by transfer gain. The equal-target mean Spearman correlation was **-0.155 [-0.322, +0.149]** with two positive and four negative targets. Excluding both within-Harvey directions gave **-0.229 [-0.394, +0.088]**. All 2,000 draws were defined for both means.

## What was tested

The six held-out xBD grids represent five event blocks. Each target had seven external donors, including Midwest and Santa Rosa, whose target labels were reserved for calibration. The six grids were excluded from validation and have previously been analyzed in run_001. Each donor supplied three step-8 payloads. The evaluation comprises 126 external runs, 18 own-adapter runs and six source baselines across 460 TEST tiles and 14,567 building boxes. The paired inference inputs passed 150 bitwise replays on an RTX 5050 Laptop GPU. Each used a fresh California-trained YOLOv8s, frozen base parameters and buffers, strict adapter restoration and zero additional updates.

The diagonal Gaussian score used the original 896-dimensional bypassed features and population variances. With variance floor ε = 10⁻⁶ and temperature τ = 896, K = exp(−Dₛᵧₘ/896). For each dimension, let v and w be floored target and donor variances and let Δμ be the difference in their means. The dimension contributes [v/w + w/v − 2 + (Δμ)²(1/v + 1/w)]/4 to Dₛᵧₘ. The calculation matched the mean of the two directional KL divergences. Every donor and DESC_B descriptor used eight role-disjoint originals. The sealed score file includes all unrounded scores and distance diagnostics. No primary variances were floored and no K underflowed to zero. Symmetry holds for the same two descriptors. A reverse handoff compares a different ADAPT and DESC_B pair.

## H1 association

| Target | Groups | Spearman ρ | Paired 95% interval | Top K | Best AP | Regret (pp) |
|---|---:|---:|---:|---|---|---:|
| Harvey North | 25 | +0.143 | [-0.286, +0.357] | Harvey South | Harvey South | 0.0000 |
| Harvey South | 9 | -0.214 | [-0.608, +0.179] | Michael | Matthew | 0.0171 |
| Matthew | 9 | -0.107 | [-0.714, +0.750] | Santa Rosa | Harvey South | 0.0452 |
| Michael | 33 | -0.607 | [-0.750, -0.071] | Santa Rosa | Matthew | 0.0745 |
| Mexico | 9 | +0.143 | [-0.536, +0.750] | Palu | Michael | 0.0747 |
| Palu | 9 | -0.286 | [-0.571, +0.786] | Michael | Mexico | 0.0328 |

The primary estimand uses mean gain over the three adaptation orders before ranking donors within each target. Each target contributes one correlation. The paired bootstrap resampled spatial overlap groups within target and used the same draw of three orders across all competing models and grids. It recomputed COCO AP from matched detections and labels and then reranked gains. The intervals condition on these acquisitions, the donor bank and the descriptors. There were five event blocks and substantial reuse of donor histories.

The AP50 secondary endpoint gave -0.149 [-0.250, +0.179]. Pooled AP50–95 source-relative Spearman was +0.104 [-0.114, +0.213] and pooled Kendall τ-b was +0.062. The pooled switching correlation between ΔK and gain over own was +0.369 [+0.141, +0.544]. Pooled scores can reflect systematic differences between targets. Within each target, subtracting the same own compatibility or own AP from every donor leaves the donor ranks unchanged. The earlier run_001 estimate used a different aggregation and interval and remains historical.

## Donor selection

| Method | AP50–95 (%) | Gain vs source (pp) | Gain vs own (pp) | Top-1 hit | Top-3 hit | External oracle gap (pp) |
|---|---:|---:|---:|---:|---:|---:|
| No transfer | 4.4285 | +0.0000 | -0.0751 | — | — | +0.0979 |
| Keep own | 4.5036 | +0.0751 | +0.0000 | — | — | +0.0227 |
| Uniform random | 4.4574 | +0.0290 | -0.0462 | 14.3% | 42.9% | +0.0689 |
| KAHO KL | 4.4856 | +0.0571 | -0.0180 | 16.7% | 50.0% | +0.0407 |
| Cosine | 4.4731 | +0.0447 | -0.0305 | 0.0% | 50.0% | +0.0532 |
| Euclidean | 4.4731 | +0.0447 | -0.0305 | 0.0% | 50.0% | +0.0532 |
| Frechet | 4.4934 | +0.0649 | -0.0102 | 16.7% | 66.7% | +0.0330 |
| MMD | 4.4731 | +0.0447 | -0.0305 | 0.0% | 33.3% | +0.0532 |
| KAHO cutoff | 4.4640 | +0.0355 | +0.0096 | — | — | +0.0624 |
| External oracle | 4.5263 | +0.0979 | +0.0227 | 100.0% | 100.0% | +0.0000 |

The row for the cutoff represents retaining the reference named in its gain column if the top donor does not pass. Its absolute AP column uses the source-retention version. Uniform random is the exact expected value across each eligible pool. KAHO chose the empirically best external donor in one of six grids. Its regret was 0.0407 pp versus 0.0689 pp for random. Its paired advantage over random was +0.0282 pp with a 95% interval of [-0.0159, +0.0561] pp. The advantage is uncertain. Fréchet had the lowest observed regret among the prespecified similarity rules. The oracle used outcomes retrospectively.

Always using the top-K donor lost 0.0180 pp on average relative to keeping own and harmed four of six such decisions. The cutoff policy harmed two of six decisions and two of four accepted transfers against own. Requiring positive ΔK as well accepted zero switches, so harm per decision was zero and harm among accepted transfers was undefined.

## Frozen exploratory cutoff

ζ = 0.09604062 came from two validation directions at τ = 896. It was applied without recalibration. Benefit and harm are strictly positive and strictly negative changes in AP50–95. The primary pair-mean comparisons had zero exact ties. AUROC compares strict gain signs. The top-candidate subset has only six decisions, so its AUROC is particularly sensitive to individual outcomes.

| Candidates | Reference | Accepted helpful | Accepted harmful | Rejected helpful | Rejected harmful | Harm / decisions | Harm / accepts | AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| all directed pairs | source | 8 | 3 | 19 | 12 | 7.1% | 27.3% | 0.528 |
| all directed pairs | own | 4 | 7 | 12 | 19 | 16.7% | 63.6% | 0.438 |
| highest K per target | source | 3 | 1 | 1 | 1 | 16.7% | 25.0% | 0.875 |
| highest K per target | own | 2 | 2 | 0 | 2 | 33.3% | 50.0% | 0.750 |

## Sensitivity and limitations

- The prespecified same-event sensitivity removed both within-Harvey transfers. The six-target estimate remained negative with an interval spanning zero. Omitting one target event block at a time gave equal-target means from -0.214 to -0.064.
- Matthew produced no qualifying foreground regions across 24 adaptation updates. Its adapter still changed through the image-alignment path. It was the best donor for Harvey South and Michael despite low K. Matthew-to-Michael gained +0.1441 pp vs source. Its Dₛᵧₘ was 10,043 and ranged from 5,142 to 39,285 on single-original deletion. These changes affect descriptor distances while AP stays fixed. Across 384 perturbations, the top recommendation changed 14 times. Exploratory omission of Matthew as a donor while retaining all six targets shifted the primary point estimate to +0.082. None of those omissions alters the primary estimate or establishes a mechanism.
- Averaging the three order-specific scores and gains gave equal-target Spearman -0.095, -0.244 and -0.155 at steps 2, 4 and 8. Step 2 uses two ADAPT originals and step 4 uses four, with the same eight target originals. These estimates combine descriptor sample size and checkpoint age. The earlier snapshots are secondary frozen GPU replays.
- AP100 leaves at least 2,266 densely packed buildings beyond the count limit across TEST. The theoretical recall ceiling from this cap is 75.51% in Mexico and 71.06% in Palu. The separate sensitivity used a cap of 300 in both inference and evaluation across all 150 blocks. Every top-100 prediction prefix matched and all six source AP300 evaluations agreed with direct COCOeval. Source AP rose from 2.54% to 3.03% in Mexico and from 3.52% to 4.25% in Palu. The equal-target correlation at AP300 was -0.149. The primary analysis retains AP100.

The descriptor checks rerank the same measured step-8 outcomes. The layer checks use each existing feature scale separately. The floor perturbations use one decade around the fixed ε. The full covariance check uses OAS shrinkage and verifies its low-rank implementation against a dense calculation. The alternate encoder is the previously pinned VisDrone backbone. Its embeddings came from the same locked ADAPT and DESC_B originals, and the building detector produced every AP outcome. No diagnostic estimator calibrated a transfer rule or changed a primary setting.

| Score diagnostic | Equal-target Spearman ρ |
|---|---:|
| Primary full 896-dimensional diagonal KL | -0.155 |
| Variance floor 10⁻⁷ | -0.155 |
| Variance floor 10⁻⁵ | -0.149 |
| Layer 4, 128 features | -0.024 |
| Layer 6, 256 features | -0.018 |
| Layer 9, 512 features | -0.190 |
| Full covariance with OAS shrinkage | -0.042 |
| Frozen VisDrone backbone only | -0.155 |

**Claim assessment.** H1 is inconclusive for within-target donor ranking. Top-K selection showed a small, uncertain gain over random and worse average AP than retaining the own adapter. The absolute threshold was weak for classifying helpful transfers across all tested pairs. The results motivate checking descriptor stability and independent signals of adapter utility, such as foreground coverage or unlabeled prediction consistency, with separate development and preregistered confirmation events. Evidence here applies to the tested xBD acquisitions and fixed AP100 methodology.

## Evidence

- [All directed evaluations](results.csv), [source and own baselines](baseline_metrics.csv), [pair means](compatibility_vs_gain.csv), [ranking and regret](ranking_metrics.csv)
- [Policy comparison](donor_selection_comparison.csv), [threshold outcomes](threshold_evaluation.csv), [candidate intervals](candidate_intervals.csv), [complete bootstrap](bootstrap_intervals.json)
- [Top-K harmful transfers](high_K_harmful_transfers.csv), [negative transfers](negative_transfers.csv), [descriptor sensitivity](secondary_descriptor_spans.csv), [descriptor specification](secondary_descriptor_specification_ranks.csv), [adaptation indicators](secondary_adaptation_indicators.csv), [AP300 diagnostic](secondary_ap300/ranking_comparison.csv)
- [Protocol](PROTOCOL.md), [verification](verification.json), [figures](figures/), [reproduction](README.md)
