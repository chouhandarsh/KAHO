"""Generate the measured scientific audit in Markdown."""
from collections import Counter

import numpy as np

from audit_common import HERE, OUT, digest, read_csv, read_json, save_json, verify_preserved


EVENTS = {"hurricane-harvey":"Harvey","hurricane-harvey-north":"Harvey North",
          "hurricane-harvey-south":"Harvey South","hurricane-matthew":"Matthew",
          "hurricane-michael":"Michael","mexico-earthquake":"Mexico","midwest-flooding":"Midwest",
          "palu-tsunami":"Palu","santa-rosa-wildfire":"Santa Rosa"}
POLICIES = {"no_transfer":"No transfer","random_donor":"Random donor","highest_compatibility":"Highest K",
            "lowest_compatibility":"Lowest K, diagnostic","most_recent":"Most recent",
            "threshold_only_reference":"Absolute cutoff only, reference","positive_delta_k":"Cutoff and positive ΔK",
            "positive_delta_k_only_sensitivity":"Positive ΔK without cutoff, sensitivity",
            "random_match_gate":"Random donor, same accepted cases",
            "random_match_rate":"Random donor and gate, same event rate","offline_oracle":"Offline oracle"}
SIGNALS = {"updates":"Update count","clipped_fraction":"Fraction of updates clipped",
           "median_preclip_grad_norm":"Median pre-clip gradient norm","mean_image_loss":"Mean image alignment loss",
           "last_image_loss":"Last image alignment loss","mean_object_loss":"Mean unweighted object loss",
           "effective_object_loss_share":"Weighted object share of logged loss","foreground_mean":"Foreground regions per batch",
           "foreground_present_fraction":"Batches with foreground","adapter_l2":"Adapter L2 displacement",
           "K_Bk":"Environmental K","favorable_discrepancy_change":"Predecision decrease in alignment residual",
           "confident_foreground_count_change":"Predecision increase in confident regions"}


def f(v,digits=3):
    return "undefined" if v in ("",None) else f"{float(v):.{digits}f}"


def pc(v,digits=1):
    return "undefined" if v in ("",None) else f"{100*float(v):.{digits}f}%"


def interval(r,lo="lower",hi="upper"):
    return "unavailable" if r[lo] in ("",None) else f"[{f(r[lo])}, {f(r[hi])}]"


def main():
    stable=verify_preserved()
    h1=read_json(OUT/"h1_reproduction.json")
    geo=read_json(OUT/"geometry_verification.json")
    feat=read_json(OUT/"feature_verification.json")
    replay=read_json(OUT/"gpu_replay.json")
    identity=read_json(OUT/"identity_adjustment.json")
    stats=read_csv(OUT/"adaptation_indicators.csv")
    at8=[r for r in stats if r["step"]=="8"]
    quality=read_csv(OUT/"indicator_associations.csv")+read_csv(OUT/"unlabeled_probe_associations.csv")
    event=read_csv(OUT/"event_and_leave_one_out.csv")
    donor_drop=read_csv(OUT/"leave_one_donor_out.csv")
    mat_drop=next(r for r in donor_drop if r["omitted_donor"]=="hurricane-matthew")
    donor_rows=read_csv(OUT/"donor_consistency.csv")
    fresh={r["donor"]:r for r in donor_rows if r["receiver"]=="fresh"}
    adapted={r["donor"]:r for r in donor_rows if r["receiver"]=="adapted"}
    duration=read_csv(OUT/"duration_summary.csv")
    duration_rank={int(r["step"]):r for r in read_csv(OUT/"duration_compatibility_ranks.csv")}
    policies=read_csv(OUT/"policy_summary.csv")
    active={r["policy"]:r for r in policies if r["receiver"]=="combined"}
    comparisons=read_csv(OUT/"policy_paired_differences.csv")
    def contrast(name):
        return next(r for r in comparisons if (r["receiver"],r["comparison"],r["outcome"])==("combined",name,"gain_pp"))
    matched=contrast("positive_delta_k_minus_random_match_gate")
    low_high=contrast("lowest_compatibility_minus_highest_compatibility")
    recency=Counter(r["choice_set"] for r in read_csv(OUT/"policy_decisions.csv") if r["policy"]=="most_recent")
    newest=max(recency,key=recency.get)
    changed=read_csv(OUT/"run_001_observed_changes.csv")
    early_floor=geo["stage_summaries"]["2"]["floor_pairs"]
    geometry=geo["stage_summaries"]["8"]
    stability=geo["image_deletion"]
    secondary={r["endpoint"]:r for r in read_csv(OUT/"secondary_endpoints.csv")}
    cap={r["target"]:r for r in read_csv(OUT/"detection_cap_exposure.csv")}
    confident=next(r for r in quality if r["indicator"]=="confident_foreground_count_change")
    probe_sensitivity=read_csv(OUT/"unlabeled_probe_sensitivity.csv")
    probe_conditional=next(r for r in probe_sensitivity if (r["indicator"],r["diagnostic"])==
                           ("confident_foreground_count_change","partial_rank_given_K"))
    probe_without_matthew=next(r for r in probe_sensitivity if (r["indicator"],r["diagnostic"])==
                                ("confident_foreground_count_change","without_Matthew"))
    matthew_k=[float(r["mean_K"]) for r in read_csv(OUT/"complete_donor_target_matrix.csv")
               if r["donor"]=="hurricane-matthew" and r["role"]=="external"]
    iou_rows={round(float(r["iou"]),2):r for r in read_csv(OUT/"iou_rank_profile.csv")}
    n_updates=sum(int(r["updates"]) for r in at8)
    n_clip=sum(int(r["clipped_count"]) for r in at8)
    n_empty=sum(round(8*(1-float(r["foreground_present_fraction"]))) for r in at8)
    weight_pct=100*float(np.median([float(r["effective_object_loss_share"]) for r in at8]))

    lines=[
        "# Scientific audit of KAHO run_001","",
        "## Finding","",
        f"**The negative result reproduced without finding an implementation error.** The event-weighted "
        f"Spearman ρ was **{f(h1['estimate'])}** with a 95% interval of **{interval(h1)}**. "
        f"All five leave-one-event-out estimates were negative, but leaving out the **Matthew donor** alone "
        f"moved ρ to **{f(mat_drop['mean_rho'],6)}**. Matthew ranked unusually low by environmental "
        "compatibility and produced relatively strong detection gains. The observed relationship is "
        "sensitive to which donors are in this specific bank.","",
        "This audit uses the same xBD satellite test outcomes as run_001. All new contrasts are exploratory. "
        "The model architecture, KL equation, variance floor, temperature, transfer and detection thresholds, "
        "and split boundaries remain fixed. The audit did not train a new donor selector.","",
        "## Implementation and identity checks","",
        "| Check | Measured evidence |","|---|---|",
        f"| Symmetric KL | An independent average of the two directional KL values and a nonnegative algebraic "
        f"form agreed on {geo['independent_numeric_cases']} numerical cases and archived descriptors. Across "
        f"{geo['original_geometry_rows']} original step-8 pairs, maximum absolute D error was "
        f"{geo['max_distance_abs_difference']:.3g}. All donor and own K values reproduced. |",
        f"| Feature and input path | Verified original and quadrant hashes, native 512-square RGB, CHW float32 "
        f"and division by 255. Independently pooled stride-8, -16 and -32 maps "
        f"(128 + 256 + 512 channels). All {feat['exact_originals']} donor/target and "
        f"{feat['exact_source_originals']} source vectors were bit-exact. A nonzero adapter changed the active "
        "features and left the bypassed vector unchanged. |",
        "| Normalization | Feature vectors are spatial means per scale, then means across four quadrants. "
        "Means and variances across parent images are float64 with population variance. No feature-vector z-scoring "
        "or L2 normalization is applied. The variance floor is per dimension in the current feature units. |",
        f"| Donor and checkpoint | All 72 saved packages passed SHA-256, source, schema, step, seed, "
        f"and accepted-parent history checks. The corrupt-packet control was rejected. Strict loading matched all "
        f"adapter entries and left {replay['frozen_base_entries']} source entries unchanged. |",
        f"| Detection and ΔAP | All {geo['verified_delta_ap_rows']} rows match their checkpoint and own reference "
        f"on identical TEST tiles. The GPU audit reproduced all {replay['step8_identical']} step-8 prediction arrays, "
        "and the independent AP scorer reproduced their AP metrics. ΔAP is 100 times the subtraction of AP50–95 "
        "fractions and is reported in percentage points. |","",
        "Within a fixed target and order, both own K and own AP are constants over donors. Subtraction changes "
        "the zero reference and can change whether a transfer is helpful. It leaves the two donor ranks unchanged. "
        "The 36 receiver rows represent 18 distinct target-order rank comparisons. Orders reuse donor histories "
        "and image sets, so the event bootstrap uses five independent blocks.","",
        "## What the score measures","",
        r"$$D_{\rm sym}=\frac14\sum_\ell\left[\frac{(v_\ell-w_\ell)^2}{v_\ell w_\ell}+(\mu_\ell-\nu_\ell)^2\left(\frac{1}{v_\ell}+\frac{1}{w_\ell}\right)\right].$$","",
        "The first term compares floored variances. The second weights squared differences in feature means by "
        "inverse variances. K = exp(−D/τ) is strictly decreasing for positive τ. At step 8 none of the external "
        "comparisons hit the floor or underflowed. Changing the temperature would preserve these donor ranks. "
        "The score has no information about whether a detector ranks true buildings ahead of false detections "
        "or whether a learned residual is useful on the target.","",
        f"The squared mean shift accounts for a median {pc(geometry['mean_share_median'])} of step-8 distance. "
        f"The nine largest coordinates account for a median {pc(geometry['top_9_channels_share_median'])}, "
        f"and one coordinate contributes up to {pc(geometry['top_channel_share_max'])}. The stride-32 features "
        f"contribute a median {pc(geometry['stride32_share_median'])} and supply 512 of the 896 dimensions. "
        "Single-parent deletion changed the top donor in "
        f"{stability['target']['changed']}/{stability['target']['tests']} target perturbations and "
        f"{stability['donor']['changed']}/{stability['donor']['tests']} donor perturbations. Local descriptor noise "
        "can change some decisions, although most observed step-8 winners survived those deletions.","",
        "## Event influence and donor-target matrices","",
        "| Event block | Within-event ρ | Distinct target-order groups | ρ without this event | 95% leave-out interval |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in event:
        lines.append(f"| {EVENTS[r['site']]} | {f(r['event_rho'])} | {r['unique_target_order_groups']} | "
                     f"{f(r['leave_one_event_out'])} | {interval(r,'loo_lower','loo_upper')} |")
    lines += [
        "",
        "Omitting Michael attenuates the negative result most. Omitting Mexico makes it more negative. Three of "
        "the leave-out intervals span zero. The leave-out point estimates have four event blocks each, "
        "and the intervals are exploratory.","",
        "![Within-event and leave-one-event-out correlations](results/event_influence.png)","",
        "The plots include every donor for each of the six held-out grids. They show mean K and corresponding "
        "actual AP gain over three orders. The diagonal shows the target's own checkpoint for context. "
        "The complete CSV includes the compatibility of the two validation target grids, with their unmeasured "
        "complete TEST outcomes left blank.","",
        "![Complete compatibility and measured gain matrices](results/donor_target_matrices.png)","",
        "[Numeric matrix](results/complete_donor_target_matrix.csv) · [KL components](results/distance_components.csv) · "
        "[Parent deletion checks](results/descriptor_leave_one_image.csv)","",
        f"At the same detector settings, the secondary AP50 endpoint gives ρ = "
        f"{f(secondary['AP50']['estimate'])} {interval(secondary['AP50'])}. Precision and recall at the fixed "
        f"operating point give {f(secondary['precision']['estimate'])} and "
        f"{f(secondary['recall']['estimate'])}. The cap of 100 detections per tile makes at least "
        f"{cap['palu-tsunami']['minimum_unmatchable_under_AP100']} Palu labels and "
        f"{cap['mexico-earthquake']['minimum_unmatchable_under_AP100']} Mexico labels unmatchable even "
        "if every permitted detection matched a different label. This is a measurement constraint shared "
        "by candidates in those grids. The audit retained the cap and the primary metric.","",
        f"The per-IoU decomposition reproduced archived AP50 and mean AP50–95. The descriptive association "
        f"was {f(iou_rows[.65]['estimate'])} at IoU 0.65, {f(iou_rows[.70]['estimate'])} at 0.70 and "
        f"{f(iou_rows[.90]['estimate'])} at 0.90. The pattern was uneven across stricter endpoints. "
        "This locates the disagreement on the original AP grid. It does not isolate box localization from "
        "detection or confidence ranking effects.","",
        "![Association across the original IoU grid](results/iou_profile.png)","",
        "[Per-IoU estimates](results/iou_rank_profile.csv) · [AP100 exposure](results/detection_cap_exposure.csv)","",
        "## Donor heterogeneity","",
        "| Donor | Eligible events | Gain vs fresh (pp) | Gain vs adapted (pp) | Above peer mean in eligible events |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in sorted(fresh.values(),key=lambda row:-float(row["centered_gain_pp"])):
        lines.append(f"| {EVENTS[r['donor']]} | {r['eligible_events']} | {f(r['gain_pp'])} | "
                     f"{f(adapted[r['donor']]['gain_pp'])} | {r['above_peer_mean_events']} |")
    lines += [
        "",
        f"Matthew beat the same-decision peer mean in all four eligible event blocks. Its mean K across orders ranged "
        f"from {min(matthew_k):.2g} to {max(matthew_k):.2g} across external targets, entirely below the fixed absolute "
        "cutoff of 0.09604. Palu was below the peer mean in all four of its eligible events. "
        "The table controls target context through same-decision centering and separately reports unadjusted gain. "
        "The matched-pair table compares donors only where both were candidates.","",
        f"The pooled rank correlation was {f(identity['raw_rank_correlation'])}. A descriptive least-squares "
        f"adjustment for donor identity and fixed target-order blocks gave a partial rank correlation of "
        f"{f(identity['partial_rank_correlation'])}. Those factors explain "
        f"{pc(identity['ap_rank_variance_explained_by_donor_and_block'])} of the pooled AP-rank variation in that fit. "
        "This is consistent with differences between donors driving part of the apparent compatibility signal. "
        "It neither identifies the cause of Matthew's behavior nor supports using donor identity as a field rule.","",
        "![Donor gains relative to the other candidates by event](results/donor_consistency.png)","",
        "[Donor effects by event](results/donor_by_event.csv) · [Matched donor pairs](results/donor_matched_pairs.csv) · "
        "[All donor omissions](results/leave_one_donor_out.csv)","",
        "## Duration, optimization and foreground","",
        "| Receiver | Donor updates | Mean ΔAP (pp) | Paired difference vs 8 (pp) | 95% interval |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in duration:
        lines.append(f"| {r['receiver']} | {r['step']} | {f(r['gain_pp_estimate'])} | "
                     f"{f(r['versus_step8_pp_estimate'])} | {interval(r,'versus_step8_pp_lower','versus_step8_pp_upper')} |")
    lines += [
        "",
        "The duration sweep kept the step-8 receiver state and test images fixed for each comparison and installed "
        "the logged 2-, 4- or 8-update donor prefix. This isolates checkpoint choice for the same donor/order histories. "
        "It does not generalize the duration effect to other adaptation schedules.","",
        f"The eight-update checkpoint averaged {f(-float(next(r['versus_step8_pp_estimate'] for r in duration if r['receiver']=='fresh' and r['step']=='2')))} "
        "pp more AP than the two-update checkpoint on these matched histories. The final compatibility "
        "ranking was more negative despite the gain from additional adaptation.","",
        f"Compatibility using each corresponding prefix had ρ = {f(duration_rank[2]['estimate'])}, "
        f"{f(duration_rank[4]['estimate'])} and {f(duration_rank[8]['estimate'])} for 2, 4 and 8 updates. "
        f"The two-update descriptors hit the variance floor in {early_floor}/126 comparisons. They estimate "
        "variances from fewer parents while representing less-adapted weights, so changes in this ranking "
        "do not isolate the impact of longer adaptation from descriptor estimation.","",
        f"All final donors accepted eight updates. Clipping was applied on {n_clip}/{n_updates} updates and "
        f"foreground regions were absent in {n_empty}/{n_updates} batches. The median checkpoint's weighted object "
        f"term contributed {weight_pct:.5f}% of its summed logged loss. A small scalar loss contribution does not "
        "imply the same proportional gradient contribution. Logs provide total pre-clip norms and cannot tell "
        "whether clipping caused donor differences.","",
        "Matthew produced no accepted foreground regions while adapting, despite stronger external gains. "
        "Foreground counts depend on shape, scene density and the detector's confidence. They do not validate "
        "pseudo-label correctness. Image-alignment losses use changing inputs and moving statistics, so "
        "they are not measurements of convergence on a fixed held-out signal.","",
        "![Performance by donor update prefix](results/duration_comparison.png)","",
        "[All duration outcomes](results/duration_paired_outcomes.csv) · "
        "[Prefix compatibility ranks](results/duration_compatibility_ranks.csv)","",
        "## Deployment-available indicators","",
        "| Indicator | Mean ρ with gain | Unadjusted 95% event interval | Defined groups |",
        "|---|---:|---:|---:|",
    ]
    for r in quality:
        lines.append(f"| {SIGNALS[r['indicator']]} | {f(r['estimate'])} | {interval(r)} | {r['defined_groups']}/18 |")
    lines += [
        "",
        "The target probe runs each archived candidate on the eight unlabeled predecision DESC_B images. "
        "It compares the candidate with the source on a fixed-source quadratic alignment residual and on the "
        "change in confident foreground count. The probe opened no TEST images or labels. Future AP supplied "
        "the retrospective response only. These associations are unadjusted for looking at multiple signals, "
        "conditional on this donor bank, and do not validate an online model. The probe has extra inference cost.","",
        r"The alignment probe sums $J_m(B)=\frac12\sum_\ell(\bar f_{m,B,\ell}-\mu_{s,\ell})^\top"
        r"P_{s,\ell}(\bar f_{m,B,\ell}-\mu_{s,\ell})$ across three feature levels using the original source precision. "
        "The signal is J(source) minus J(candidate) on the same unlabeled probe.","",
        f"The increase in confident target regions had ρ = {f(confident['estimate'])} {interval(confident)}, "
        f"with variation in only {confident['defined_groups']}/18 target-order groups. Its descriptive partial "
        f"rank association conditional on K was {f(probe_conditional['estimate'])} {interval(probe_conditional)}. "
        f"Removing Matthew gives {f(probe_without_matthew['estimate'])} {interval(probe_without_matthew)}. "
        "This candidate merits confirmation. Confident false positives can also raise the count, and many "
        "decision groups tied on the signal.","",
        "![Exploratory deployment-available signals](results/adaptation_indicators.png)","",
        "[Unlabeled probe results](results/unlabeled_probe.csv) · "
        "[Probe sensitivity](results/unlabeled_probe_sensitivity.csv) · "
        "[Indicator sensitivity without Matthew](results/indicator_without_matthew.csv) · "
        "[Own-site AP diagnostic, evaluator only](results/retrospective_local_ap_only.csv)","",
        "## Policies on identical decisions","",
        "| Policy | Gain (pp) | Transfer rate | Harm per decision | Harm among accepted | Expected accepts of 36 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name,r in active.items():
        lines.append(f"| {POLICIES[name]} | {f(r['gain_pp_estimate'])} | {pc(r['transfer_estimate'])} | "
                     f"{pc(r['harm_per_decision_estimate'])} | {pc(r['harm_among_accepted_estimate'])} | "
                     f"{f(r['raw_expected_transfers'],1)} |")
    lines += [
        "",
        "Rates average event blocks equally. The raw expected accept count uses the 36 decision rows without "
        "event weights. Harm means strictly negative ΔAP. Harm per decision divides by all decisions. "
        "Harm among accepted divides the event-weighted harm rate by the event-weighted transfer rate, and "
        "is undefined without transfers. Random policies use exact expectations. The offline oracle sees "
        "future AP and can retain the current model.","",
        f"Lowest K exceeded highest K by {f(low_high['estimate'])} pp {interval(low_high)} on these cases. "
        "This measures the failure of positive monotonicity in the observed bank. Reversing the deployed "
        "ranking on the strength of this result would use the test outcomes to choose a rule.", "",
        f"The positive-ΔK gate used the original absolute cutoff and accepted "
        f"{f(active['positive_delta_k']['raw_expected_transfers'],0)} decisions, all fresh receiver orders "
        "on one grid. Uniform random selection in exactly those cases expects "
        f"{pc(active['random_match_gate']['harm_per_decision_estimate'])} harm per decision and "
        f"{pc(active['random_match_gate']['harm_among_accepted_estimate'])} among accepted. The observed AP "
        f"difference versus this same-gate random comparator was {f(matched['estimate'],4)} pp "
        f"{interval(matched)}. Concentration in one accepting grid limits the comparison. The second matched "
        "random baseline shuffles acceptance in expectation within event and receiver state while preserving "
        "the observed event transfer rate.","",
        f"The most-recent rule picked {EVENTS[newest]} on {recency[newest]}/36 decisions. "
        "Timestamp denotes archived checkpoint serialization order. It is not a controlled test of elapsed flight age.","",
        "![Policy AP and the two harm denominators](results/policy_performance.png)","",
        "[Policy outcomes by receiver](results/policy_summary.csv) · "
        "[Paired policy contrasts](results/policy_paired_differences.csv) · "
        "[All decision rows](results/policy_decisions.csv)","",
        "## Recommendations","",
        "1. Keep the current architecture and scoring equations as frozen references. Carry forward "
        "highest K, no transfer, frequency-matched random and the original positive-ΔK gate.",
        "2. Confirm a small preregistered panel of label-free signals on new sites. Adapter displacement, clipping "
        "saturation, and a fixed predecision target probe are measurable, but the present audit did not "
        "validate a combination rule. Keep ground-truth AP in the evaluator. Compare at matched acceptance rates "
        "and charge the extra probe inference and observation time.",
        "3. Disentangle descriptor window size from training duration in future design. Use matched acquisition "
        "orders and observation windows when comparing checkpoints, and vary detector view, domain, and "
        "foreground availability across independent donor and target libraries.",
        "4. Reserve unseen events for confirmation. Calibrate any revised rule on separate development events. "
        "Freeze the rule and outcomes before opening confirmation labels. Report event-level uncertainty, "
        "harm per decision, harm among accepted, and transfer frequency even when gains are small or negative.","",
        "## Preservation and reproducibility","",
        f"{stable:,} original run_001 files match the pre-audit SHA-256 snapshot. The audit wrote all predictions, "
        "tests, and figures under diagnostic_001. It used the complete verified score archive for retrospective outcomes.","",
    ]
    if changed:
        names=", ".join(r["file"] for r in changed)
        lines += [f"A separate direct evaluation process was observed updating {names} during the audit. "
                  "The audit did not write or restore these files. The hash ledger records the difference. "
                  "The complete verified branch and the primary audit inputs are unchanged.",""]
    lines += ["[Exact commands](README.md) · [Run hash snapshot](results/run_001_before.csv) · "
              "[Observed changes](results/run_001_observed_changes.csv) · "
              "[Checkpoint verification](results/checkpoint_verification.csv) · "
              "[Audit output hashes](results/audit_hashes.json)",""]
    (HERE/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    outputs=[p for p in OUT.glob("*") if p.is_file() and p.name!="audit_hashes.json"]
    scripts=list(HERE.glob("*.py"))+[HERE/"REPORT.md",HERE/"README.md"]
    save_json(OUT/"audit_hashes.json",{p.relative_to(HERE).as_posix():digest(p) for p in sorted(outputs+scripts)})
    print(HERE/"REPORT.md",flush=True)


if __name__=="__main__":
    main()
