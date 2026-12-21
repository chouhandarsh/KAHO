# Scientific audit of KAHO run_001

## Finding

**The negative result reproduced without finding an implementation error.** The event-weighted Spearman ρ was **-0.217** with a 95% interval of **[-0.410, -0.031]**. All five leave-one-event-out estimates were negative, but leaving out the **Matthew donor** alone moved ρ to **-0.000476**. Matthew ranked unusually low by environmental compatibility and produced relatively strong detection gains. The observed relationship is sensitive to which donors are in this specific bank.

This audit uses the same xBD satellite test outcomes as run_001. All new contrasts are exploratory. The model architecture, KL equation, variance floor, temperature, transfer and detection thresholds, and split boundaries remain fixed. The audit did not train a new donor selector.

## Implementation and identity checks

| Check | Measured evidence |
|---|---|
| Symmetric KL | An independent average of the two directional KL values and a nonnegative algebraic form agreed on 61 numerical cases and archived descriptors. Across 192 original step-8 pairs, maximum absolute D error was 4.55e-13. All donor and own K values reproduced. |
| Feature and input path | Verified original and quadrant hashes, native 512-square RGB, CHW float32 and division by 255. Independently pooled stride-8, -16 and -32 maps (128 + 256 + 512 channels). All 128 donor/target and 254 source vectors were bit-exact. A nonzero adapter changed the active features and left the bypassed vector unchanged. |
| Normalization | Feature vectors are spatial means per scale, then means across four quadrants. Means and variances across parent images are float64 with population variance. No feature-vector z-scoring or L2 normalization is applied. The variance floor is per dimension in the current feature units. |
| Donor and checkpoint | All 72 saved packages passed SHA-256, source, schema, step, seed, and accepted-parent history checks. The corrupt-packet control was rejected. Strict loading matched all adapter entries and left 355 source entries unchanged. |
| Detection and ΔAP | All 252 rows match their checkpoint and own reference on identical TEST tiles. The GPU audit reproduced all 144 step-8 prediction arrays, and the independent AP scorer reproduced their AP metrics. ΔAP is 100 times the subtraction of AP50–95 fractions and is reported in percentage points. |

Within a fixed target and order, both own K and own AP are constants over donors. Subtraction changes the zero reference and can change whether a transfer is helpful. It leaves the two donor ranks unchanged. The 36 receiver rows represent 18 distinct target-order rank comparisons. Orders reuse donor histories and image sets, so the event bootstrap uses five independent blocks.

## What the score measures

$$D_{\rm sym}=\frac14\sum_\ell\left[\frac{(v_\ell-w_\ell)^2}{v_\ell w_\ell}+(\mu_\ell-\nu_\ell)^2\left(\frac{1}{v_\ell}+\frac{1}{w_\ell}\right)\right].$$

The first term compares floored variances. The second weights squared differences in feature means by inverse variances. K = exp(−D/τ) is strictly decreasing for positive τ. At step 8 none of the external comparisons hit the floor or underflowed. Changing the temperature would preserve these donor ranks. The score has no information about whether a detector ranks true buildings ahead of false detections or whether a learned residual is useful on the target.

The squared mean shift accounts for a median 67.5% of step-8 distance. The nine largest coordinates account for a median 21.1%, and one coordinate contributes up to 26.0%. The stride-32 features contribute a median 58.9% and supply 512 of the 896 dimensions. Single-parent deletion changed the top donor in 3/48 target perturbations and 11/336 donor perturbations. Local descriptor noise can change some decisions, although most observed step-8 winners survived those deletions.

## Event influence and donor-target matrices

| Event block | Within-event ρ | Distinct target-order groups | ρ without this event | 95% leave-out interval |
|---|---:|---:|---:|---:|
| Harvey | -0.036 | 6 | -0.262 | [-0.488, -0.030] |
| Matthew | -0.298 | 3 | -0.196 | [-0.438, 0.012] |
| Michael | -0.571 | 3 | -0.128 | [-0.268, 0.012] |
| Mexico | 0.060 | 3 | -0.286 | [-0.488, -0.101] |
| Palu | -0.238 | 3 | -0.211 | [-0.438, 0.012] |

Omitting Michael attenuates the negative result most. Omitting Mexico makes it more negative. Three of the leave-out intervals span zero. The leave-out point estimates have four event blocks each, and the intervals are exploratory.

![Within-event and leave-one-event-out correlations](results/event_influence.png)

The plots include every donor for each of the six held-out grids. They show mean K and corresponding actual AP gain over three orders. The diagonal shows the target's own checkpoint for context. The complete CSV includes the compatibility of the two validation target grids, with their unmeasured complete TEST outcomes left blank.

![Complete compatibility and measured gain matrices](results/donor_target_matrices.png)

[Numeric matrix](results/complete_donor_target_matrix.csv) · [KL components](results/distance_components.csv) · [Parent deletion checks](results/descriptor_leave_one_image.csv)

At the same detector settings, the secondary AP50 endpoint gives ρ = -0.011 [-0.194, 0.185]. Precision and recall at the fixed operating point give 0.006 and -0.053. The cap of 100 detections per tile makes at least 1229 Palu labels and 1006 Mexico labels unmatchable even if every permitted detection matched a different label. This is a measurement constraint shared by candidates in those grids. The audit retained the cap and the primary metric.

The per-IoU decomposition reproduced archived AP50 and mean AP50–95. The descriptive association was -0.229 at IoU 0.65, -0.250 at 0.70 and -0.262 at 0.90. The pattern was uneven across stricter endpoints. This locates the disagreement on the original AP grid. It does not isolate box localization from detection or confidence ranking effects.

![Association across the original IoU grid](results/iou_profile.png)

[Per-IoU estimates](results/iou_rank_profile.csv) · [AP100 exposure](results/detection_cap_exposure.csv)

## Donor heterogeneity

| Donor | Eligible events | Gain vs fresh (pp) | Gain vs adapted (pp) | Above peer mean in eligible events |
|---|---:|---:|---:|---:|
| Matthew | 4 | 0.090 | 0.025 | 4 |
| Harvey North | 5 | 0.062 | -0.018 | 4 |
| Michael | 4 | 0.057 | 0.014 | 3 |
| Harvey South | 5 | 0.058 | 0.020 | 3 |
| Midwest | 5 | 0.027 | -0.032 | 2 |
| Santa Rosa | 5 | 0.025 | -0.034 | 2 |
| Mexico | 4 | -0.004 | -0.083 | 1 |
| Palu | 4 | -0.060 | -0.133 | 0 |

Matthew beat the same-decision peer mean in all four eligible event blocks. Its mean K across orders ranged from 8.6e-09 to 1.4e-05 across external targets, entirely below the fixed absolute cutoff of 0.09604. Palu was below the peer mean in all four of its eligible events. The table controls target context through same-decision centering and separately reports unadjusted gain. The matched-pair table compares donors only where both were candidates.

The pooled rank correlation was -0.187. A descriptive least-squares adjustment for donor identity and fixed target-order blocks gave a partial rank correlation of 0.051. Those factors explain 42.4% of the pooled AP-rank variation in that fit. This is consistent with differences between donors driving part of the apparent compatibility signal. It neither identifies the cause of Matthew's behavior nor supports using donor identity as a field rule.

![Donor gains relative to the other candidates by event](results/donor_consistency.png)

[Donor effects by event](results/donor_by_event.csv) · [Matched donor pairs](results/donor_matched_pairs.csv) · [All donor omissions](results/leave_one_donor_out.csv)

## Duration, optimization and foreground

| Receiver | Donor updates | Mean ΔAP (pp) | Paired difference vs 8 (pp) | 95% interval |
|---|---:|---:|---:|---:|
| fresh | 2 | 0.010 | -0.021 | [-0.039, -0.010] |
| fresh | 4 | 0.016 | -0.015 | [-0.026, -0.006] |
| fresh | 8 | 0.031 | 0.000 | [0.000, 0.000] |
| adapted | 2 | -0.049 | -0.021 | [-0.039, -0.010] |
| adapted | 4 | -0.044 | -0.015 | [-0.026, -0.006] |
| adapted | 8 | -0.028 | 0.000 | [0.000, 0.000] |

The duration sweep kept the step-8 receiver state and test images fixed for each comparison and installed the logged 2-, 4- or 8-update donor prefix. This isolates checkpoint choice for the same donor/order histories. It does not generalize the duration effect to other adaptation schedules.

The eight-update checkpoint averaged 0.021 pp more AP than the two-update checkpoint on these matched histories. The final compatibility ranking was more negative despite the gain from additional adaptation.

Compatibility using each corresponding prefix had ρ = -0.095, -0.208 and -0.217 for 2, 4 and 8 updates. The two-update descriptors hit the variance floor in 126/126 comparisons. They estimate variances from fewer parents while representing less-adapted weights, so changes in this ranking do not isolate the impact of longer adaptation from descriptor estimation.

All final donors accepted eight updates. Clipping was applied on 186/192 updates and foreground regions were absent in 84/192 batches. The median checkpoint's weighted object term contributed 0.00025% of its summed logged loss. A small scalar loss contribution does not imply the same proportional gradient contribution. Logs provide total pre-clip norms and cannot tell whether clipping caused donor differences.

Matthew produced no accepted foreground regions while adapting, despite stronger external gains. Foreground counts depend on shape, scene density and the detector's confidence. They do not validate pseudo-label correctness. Image-alignment losses use changing inputs and moving statistics, so they are not measurements of convergence on a fixed held-out signal.

![Performance by donor update prefix](results/duration_comparison.png)

[All duration outcomes](results/duration_paired_outcomes.csv) · [Prefix compatibility ranks](results/duration_compatibility_ranks.csv)

## Deployment-available indicators

| Indicator | Mean ρ with gain | Unadjusted 95% event interval | Defined groups |
|---|---:|---:|---:|
| Update count | undefined | unavailable | 0/18 |
| Fraction of updates clipped | -0.106 | [-0.309, 0.134] | 18/18 |
| Median pre-clip gradient norm | -0.246 | [-0.440, -0.061] | 18/18 |
| Mean image alignment loss | 0.062 | [-0.221, 0.367] | 18/18 |
| Last image alignment loss | -0.007 | [-0.357, 0.321] | 18/18 |
| Mean unweighted object loss | -0.333 | [-0.502, -0.164] | 18/18 |
| Weighted object share of logged loss | -0.196 | [-0.506, 0.090] | 18/18 |
| Foreground regions per batch | -0.358 | [-0.705, -0.012] | 18/18 |
| Batches with foreground | -0.268 | [-0.552, -0.021] | 18/18 |
| Adapter L2 displacement | 0.280 | [-0.079, 0.665] | 18/18 |
| Environmental K | -0.217 | [-0.410, -0.031] | 18/18 |
| Predecision decrease in alignment residual | 0.173 | [-0.226, 0.566] | 18/18 |
| Predecision increase in confident regions | 0.383 | [0.034, 0.685] | 11/18 |

The target probe runs each archived candidate on the eight unlabeled predecision DESC_B images. It compares the candidate with the source on a fixed-source quadratic alignment residual and on the change in confident foreground count. The probe opened no TEST images or labels. Future AP supplied the retrospective response only. These associations are unadjusted for looking at multiple signals, conditional on this donor bank, and do not validate an online model. The probe has extra inference cost.

The alignment probe sums $J_m(B)=\frac12\sum_\ell(\bar f_{m,B,\ell}-\mu_{s,\ell})^\topP_{s,\ell}(\bar f_{m,B,\ell}-\mu_{s,\ell})$ across three feature levels using the original source precision. The signal is J(source) minus J(candidate) on the same unlabeled probe.

The increase in confident target regions had ρ = 0.383 [0.034, 0.685], with variation in only 11/18 target-order groups. Its descriptive partial rank association conditional on K was 0.427 [0.052, 0.802]. Removing Matthew gives 0.385 [0.027, 0.681]. This candidate merits confirmation. Confident false positives can also raise the count, and many decision groups tied on the signal.

![Exploratory deployment-available signals](results/adaptation_indicators.png)

[Unlabeled probe results](results/unlabeled_probe.csv) · [Probe sensitivity](results/unlabeled_probe_sensitivity.csv) · [Indicator sensitivity without Matthew](results/indicator_without_matthew.csv) · [Own-site AP diagnostic, evaluator only](results/retrospective_local_ap_only.csv)

## Policies on identical decisions

| Policy | Gain (pp) | Transfer rate | Harm per decision | Harm among accepted | Expected accepts of 36 |
|---|---:|---:|---:|---:|---:|
| No transfer | 0.000 | 0.0% | 0.0% | undefined | 0.0 |
| Random donor | 0.001 | 100.0% | 45.0% | 45.0% | 36.0 |
| Highest K | 0.014 | 100.0% | 38.3% | 38.3% | 36.0 |
| Lowest K, diagnostic | 0.041 | 100.0% | 26.7% | 26.7% | 36.0 |
| Most recent | -0.005 | 100.0% | 46.7% | 46.7% | 36.0 |
| Absolute cutoff only, reference | 0.018 | 70.0% | 23.3% | 33.3% | 24.0 |
| Cutoff and positive ΔK | 0.006 | 5.0% | 0.0% | 0.0% | 3.0 |
| Positive ΔK without cutoff, sensitivity | 0.012 | 20.0% | 3.3% | 16.7% | 9.0 |
| Random donor, same accepted cases | 0.001 | 5.0% | 1.7% | 33.3% | 3.0 |
| Random donor and gate, same event rate | 0.001 | 5.0% | 2.1% | 42.9% | 3.0 |
| Offline oracle | 0.072 | 85.0% | 0.0% | 0.0% | 30.0 |

Rates average event blocks equally. The raw expected accept count uses the 36 decision rows without event weights. Harm means strictly negative ΔAP. Harm per decision divides by all decisions. Harm among accepted divides the event-weighted harm rate by the event-weighted transfer rate, and is undefined without transfers. Random policies use exact expectations. The offline oracle sees future AP and can retain the current model.

Lowest K exceeded highest K by 0.026 pp [-0.003, 0.057] on these cases. This measures the failure of positive monotonicity in the observed bank. Reversing the deployed ranking on the strength of this result would use the test outcomes to choose a rule.

The positive-ΔK gate used the original absolute cutoff and accepted 3 decisions, all fresh receiver orders on one grid. Uniform random selection in exactly those cases expects 1.7% harm per decision and 33.3% among accepted. The observed AP difference versus this same-gate random comparator was 0.0045 pp [0.000, 0.014]. Concentration in one accepting grid limits the comparison. The second matched random baseline shuffles acceptance in expectation within event and receiver state while preserving the observed event transfer rate.

The most-recent rule picked Santa Rosa on 36/36 decisions. Timestamp denotes archived checkpoint serialization order. It is not a controlled test of elapsed flight age.

![Policy AP and the two harm denominators](results/policy_performance.png)

[Policy outcomes by receiver](results/policy_summary.csv) · [Paired policy contrasts](results/policy_paired_differences.csv) · [All decision rows](results/policy_decisions.csv)

## Recommendations

1. Keep the current architecture and scoring equations as frozen references. Carry forward highest K, no transfer, frequency-matched random and the original positive-ΔK gate.
2. Confirm a small preregistered panel of label-free signals on new sites. Adapter displacement, clipping saturation, and a fixed predecision target probe are measurable, but the present audit did not validate a combination rule. Keep ground-truth AP in the evaluator. Compare at matched acceptance rates and charge the extra probe inference and observation time.
3. Disentangle descriptor window size from training duration in future design. Use matched acquisition orders and observation windows when comparing checkpoints, and vary detector view, domain, and foreground availability across independent donor and target libraries.
4. Reserve unseen events for confirmation. Calibrate any revised rule on separate development events. Freeze the rule and outcomes before opening confirmation labels. Report event-level uncertainty, harm per decision, harm among accepted, and transfer frequency even when gains are small or negative.

## Preservation and reproducibility

461 original run_001 files match the pre-audit SHA-256 snapshot. The audit wrote all predictions, tests, and figures under diagnostic_001. It used the complete verified score archive for retrospective outcomes.

A separate direct evaluation process was observed updating satellite_h1/audit.json, satellite_h1/donor_scatter.pdf, satellite_h1/evaluations.csv during the audit. The audit did not write or restore these files. The hash ledger records the difference. The complete verified branch and the primary audit inputs are unchanged.

[Exact commands](README.md) · [Run hash snapshot](results/run_001_before.csv) · [Observed changes](results/run_001_observed_changes.csv) · [Checkpoint verification](results/checkpoint_verification.csv) · [Audit output hashes](results/audit_hashes.json)
