"""Order-averaged H1, fixed policies, and paired uncertainty."""
from collections import defaultdict

import numpy as np
from scipy.stats import kendalltau, rankdata

from inputs import (ARMS, CUTOFF, DONORS, OUT, SEEDS, TARGETS, digest, read_csv, read_json,
                    save_csv, save_json)

RANKERS = {"KAHO KL": ("K", -1), "Cosine": ("cosine", -1), "Euclidean": ("euclidean", 1),
           "Frechet": ("frechet_squared", 1), "MMD": ("mmd_squared", 1)}
SCOPES = ("all", "exclude_same_event")
REFERENCES = ("source", "own")
ENDPOINTS = ("ap50_95", "ap50")


def mean(x):
    return float(np.mean(x))


def event(target):
    return "hurricane-harvey" if target.startswith("hurricane-harvey-") else target


def spearman(x, y):
    a, b = rankdata(x, axis=-1), rankdata(y, axis=-1)
    a, b = a - a.mean(axis=-1, keepdims=True), b - b.mean(axis=-1, keepdims=True)
    scale = np.sqrt(np.sum(a*a, axis=-1) * np.sum(b*b, axis=-1))
    return np.divide(np.sum(a*b, axis=-1), scale, out=np.full_like(scale, np.nan), where=scale != 0)


def finite(x):
    return float(x) if np.isfinite(x) else None


def interval(draws):
    values = np.asarray(draws)
    defined = values[np.isfinite(values)]
    return dict(lower=float(np.percentile(defined, 2.5)) if len(defined) else None,
                upper=float(np.percentile(defined, 97.5)) if len(defined) else None,
                defined=int(len(defined)), undefined=int(values.size - len(defined)))


def gains(point, source, own):
    return {f"{metric}_gain_vs_{r}_pp": 100 * (float(point[metric]) - float(base[metric]))
            for metric in ENDPOINTS for r, base in zip(REFERENCES, (source, own))}


def tables():
    measures = read_csv(OUT / "all_evaluations.csv")
    blocks = {(r["target"], r["model"], int(r["order"])): r for r in measures}
    scores = {(r["target"], r["donor"], int(r["order"])): r
              for r in read_csv(OUT / "frozen_scores.csv")}
    assert len(blocks) == 150 and len(scores) == 144
    assert set(blocks) == {(t, d, s) for t in TARGETS for d, s in ARMS}
    baseline, result = [], []
    for (target, donor, seed), point in blocks.items():
        if donor in {"source", target}:
            baseline.append(dict(baseline="source" if seed == 0 else "own", **point))
            continue
        source, own = blocks[target, "source", 0], blocks[target, target, seed]
        score = {k: v for k, v in scores[target, donor, seed].items()
                 if k not in {"target", "donor", "order"}}
        result.append(dict(target=target, donor=donor, order=seed, same_event=event(target) == event(donor),
                           **score, **{k: v for k, v in point.items() if k not in {"target", "model", "order"}},
                           **{f"{r}_{m}": float(base[m]) for r, base in zip(REFERENCES, (source, own))
                              for m in ENDPOINTS}, **gains(point, source, own)))
    save_csv(OUT / "baseline_metrics.csv", baseline)
    save_csv(OUT / "results.csv", result)
    fields = ["D_sym", "K", "K_own", "DeltaK", "cosine", "euclidean", "frechet_squared", "mmd_squared",
              "distance_mean_term", "top_dimension_share", *ENDPOINTS]
    fields += [k for k in result[0] if k.endswith("_pp") or k.startswith(("source_ap", "own_ap"))]
    groups = defaultdict(list)
    for row in result:
        groups[row["target"], row["donor"]].append(row)
    pairs = [dict(target=t, donor=d, same_event=items[0]["same_event"], orders=len(items),
                  **{f: mean([float(r[f]) for r in items]) for f in fields})
             for (t, d), items in groups.items()]
    assert len(result) == 126 and len(pairs) == 42 and len(baseline) == 24
    assert all(p["orders"] == len(SEEDS) for p in pairs)
    save_csv(OUT / "compatibility_vs_gain.csv", pairs)
    high_k = sorted((p for p in pairs if p["ap50_95_gain_vs_source_pp"] < 0),
                    key=lambda p: (-p["K"], p["target"], p["donor"]))
    save_csv(OUT / "high_K_harmful_transfers.csv", high_k[:10], list(pairs[0]))
    save_csv(OUT / "negative_transfers.csv", [
        p for p in pairs if min(p[f"ap50_95_gain_vs_{r}_pp"] for r in REFERENCES) < 0], list(pairs[0]))
    return pairs, result


def boot_arrays():
    block_data = {}
    for target in TARGETS:
        with np.load(OUT / f"bootstrap_{target}.npz") as data:
            ap = data["ap"]
            index = np.vstack([np.arange(len(SEEDS)), data["order_indices"]])
        draw_idx = np.arange(len(index))[:, None]
        block_data[target] = {"source": ap[0]}
        for j, donor in enumerate(DONORS):
            donor_ap = ap[1 + j * len(SEEDS):1 + (j + 1) * len(SEEDS)]
            block_data[target][donor] = donor_ap[index, draw_idx].mean(axis=1)
    return block_data


def subset(pairs, scope):
    return [r for r in pairs if scope == "all" or not r["same_event"]]


def rankings(pairs, boot):
    records, uncertainty = [], {}
    for scope in SCOPES:
        pools = subset(pairs, scope)
        uncertainty[scope] = {}
        for endpoint in ENDPOINTS:
            metric = 1 if endpoint == "ap50_95" else 0
            for ref in REFERENCES:
                key = f"{endpoint}_gain_vs_{ref}_pp"
                score_key = "K" if ref == "source" else "DeltaK"
                global_x, global_y, draws = [], [], []
                for target in TARGETS:
                    pool = [r for r in pools if r["target"] == target]
                    x = np.array([r[score_key] for r in pool])
                    baseline = boot[target]["source" if ref == "source" else target][:, metric]
                    y = np.stack([100 * (boot[target][r["donor"]][:, metric] - baseline)
                                  for r in pool], axis=-1)
                    np.testing.assert_allclose(y[0], [r[key] for r in pool], atol=1e-11, rtol=0)
                    # Keep primary point comparisons on the stored order means.
                    y[0] = [r[key] for r in pool]
                    rho = spearman(x, y)
                    selected = min(pool, key=lambda p: (-p["K"], p["donor"]))
                    best = max(p[key] for p in pool)
                    records.append(dict(scope=scope, endpoint=endpoint, baseline=ref, target=target,
                                        donors=len(pool), spearman=finite(rho[0]),
                                        kendall_tau_b=finite(kendalltau(x, y[0]).statistic),
                                        kaho_selected=selected["donor"],
                                        best_donors="|".join(p["donor"] for p in pool if p[key] == best),
                                        regret_pp=best-selected[key], **interval(rho[1:])))
                    draws.append(rho)
                    global_x.extend(x.tolist())
                    global_y.append(y)
                per_target = np.stack(draws)
                n = np.isfinite(per_target).sum(axis=0)
                average = np.divide(np.nansum(per_target, axis=0), n, where=n > 0,
                                    out=np.full(n.shape, np.nan))
                pooled_y = np.concatenate(global_y, axis=-1)
                pooled = spearman(global_x, pooled_y)
                uncertainty[scope][key] = dict(
                    average_target=dict(estimate=finite(average[0]), **interval(average[1:])),
                    pooled=dict(estimate=finite(pooled[0]), **interval(pooled[1:])),
                    pooled_kendall_tau_b=finite(kendalltau(global_x, pooled_y[0]).statistic),
                    positive_targets=int((per_target[:, 0] > 0).sum()),
                    negative_targets=int((per_target[:, 0] < 0).sum()),
                    zero_targets=int((per_target[:, 0] == 0).sum()),
                    undefined_targets=int((~np.isfinite(per_target[:, 0])).sum()),
                    all_targets_defined_draws=int((n[1:] == len(TARGETS)).sum()))
    save_csv(OUT / "ranking_metrics.csv", records)
    return uncertainty


def decisions(pairs, boot):
    details, summaries, uncertainty = [], [], {}
    for scope in SCOPES:
        pools = subset(pairs, scope)
        for ref in REFERENCES:
            decision_draws = defaultdict(list)
            for target in TARGETS:
                pool = [r for r in pools if r["target"] == target]
                ds = [r["donor"] for r in pool]
                policy_ranks = {k: sorted(range(len(pool)), key=lambda i: (sign * pool[i][v], ds[i]))
                                for k, (v, sign) in RANKERS.items()}
                extern = np.stack([boot[target][d][:, 1] for d in ds], axis=-1)
                source, own = boot[target]["source"][:, 1], boot[target][target][:, 1]
                reference = source if ref == "source" else own
                oracle = extern.max(axis=1)
                choices = {k: ([ds[i[0]]], extern[:, i[:1]], 1,
                               (extern[:, i[0]] == oracle).astype(float),
                               (extern[:, i[:3]] == oracle[:, None]).any(axis=1).astype(float))
                           for k, i in policy_ranks.items()}
                ties = (extern == oracle[:, None]).sum(axis=1)
                n = len(ds)
                misses = np.prod([(n - ties - i).clip(0) / (n - i) for i in range(3)], axis=0)
                winner = [ds[i] for i in np.flatnonzero(extern[0] == oracle[0])]
                choices.update({
                    "Uniform random": (ds, extern, 1, ties/n, 1-misses),
                    "External oracle": (winner, oracle[:, None], 1, 1.0, 1.0),
                    "No transfer": (["source"], source[:, None], 0, None, None),
                    "Keep own": ([target], own[:, None], 0, None, None),
                    "Oracle including retention": (winner if oracle[0] > reference[0] else [ref],
                                                  np.maximum(oracle, reference)[:, None],
                                                  int(oracle[0] > reference[0]), None, None),
                })
                top = policy_ranks["KAHO KL"][0]
                for method, accept in {
                    "KAHO cutoff": pool[top]["K"] >= CUTOFF,
                    "KAHO cutoff and positive DeltaK": pool[top]["K"] >= CUTOFF and pool[top]["DeltaK"] > 0,
                }.items():
                    if method.endswith("DeltaK") and ref != "own":
                        continue
                    choices[method] = (([ds[top]], extern[:, top:top+1], 1, None, None)
                                       if accept else ([ref], reference[:, None], 0, None, None))
                for method, (selected, score, switched, top1, top3) in choices.items():
                    effect = 100 * (score - reference[:, None])
                    avg_ap = score.mean(axis=1)
                    gain = effect.mean(axis=1)
                    regret = 100 * (oracle - avg_ap)
                    harm = (effect < 0).mean(axis=1)
                    decision_draws[method].append(np.stack([
                        gain, regret, harm, 100*(np.maximum(oracle, reference) - avg_ap),
                        np.full(len(gain), np.nan) if top1 is None else np.broadcast_to(top1, gain.shape),
                        np.full(len(gain), np.nan) if top3 is None else np.broadcast_to(top3, gain.shape)]))
                    details.append(dict(scope=scope, baseline=ref, target=target, policy=method,
                                        selected="|".join(selected), ap50_95=float(avg_ap[0]),
                                        gain_pp=float(gain[0]), external_oracle_gap_pp=float(regret[0]),
                                        retention_oracle_gap_pp=float(100 * (max(oracle[0], reference[0]) - avg_ap[0])),
                                        positive_fraction=mean(effect[0] > 0), negative_fraction=float(harm[0]),
                                        zero_fraction=mean(effect[0] == 0), transfer_frequency=switched,
                                        harmful_per_decision=float(harm[0])*switched,
                                        top1_hit=None if top1 is None else float(decision_draws[method][-1][4, 0]),
                                        top3_hit=None if top3 is None else float(decision_draws[method][-1][5, 0])))
            labels = ("gain_pp", "external_oracle_gap_pp", "negative_fraction", "retention_oracle_gap_pp",
                      "top1_hit", "top3_hit")
            for method, data in decision_draws.items():
                relevant = [r for r in details if (r["scope"], r["baseline"], r["policy"]) == (scope, ref, method)]
                aggregate = {k: mean([r[k] for r in relevant]) for k in relevant[0]
                             if k not in {"scope", "baseline", "policy", "target", "selected"}
                             and relevant[0][k] is not None}
                transfer = aggregate["transfer_frequency"]
                summaries.append(dict(scope=scope, baseline=ref, policy=method, targets=len(relevant),
                                      **aggregate,
                                      **{k: None for k in ("top1_hit", "top3_hit") if k not in aggregate},
                                      harmful_among_transfers=(aggregate["harmful_per_decision"]/transfer
                                                               if transfer else None)))
                stacked = np.stack(data)
                combined = stacked.mean(axis=0)
                uncertainty.setdefault(scope, {}).setdefault(ref, {})[method] = {
                    k: interval(r[1:]) for k, r in zip(labels, combined)}
            kl = np.stack(decision_draws["KAHO KL"]).mean(axis=0)
            random = np.stack(decision_draws["Uniform random"]).mean(axis=0)
            dx = kl[0] - random[0]
            uncertainty[scope][ref]["KAHO minus random"] = dict(
                estimate_pp=float(dx[0]), **interval(dx[1:]))
    save_csv(OUT / "donor_selection_comparison.csv", summaries)
    save_csv(OUT / "donor_selection_by_target.csv", details)
    return summaries, uncertainty


def threshold(pairs):
    report = []
    for scope in SCOPES:
        directed = subset(pairs, scope)
        selected = [min((r for r in directed if r["target"] == t),
                        key=lambda r: (-r["K"], r["donor"])) for t in TARGETS]
        for pool_type, pool in (("all directed pairs", directed), ("highest K per target", selected)):
            for endpoint in ENDPOINTS:
                for ref in REFERENCES:
                    delta = np.array([r[f"{endpoint}_gain_vs_{ref}_pp"] for r in pool])
                    k = np.array([r["K"] for r in pool])
                    dk = np.array([r["DeltaK"] for r in pool])
                    options = [("absolute cutoff", k >= CUTOFF, k)]
                    if ref == "own":
                        options += [("positive DeltaK", dk > 0, dk),
                                    ("cutoff and positive DeltaK", (k >= CUTOFF) & (dk > 0), None)]
                    for rule, accepted, score in options:
                        pos, neg = delta > 0, delta < 0
                        tp, fp = int((accepted & pos).sum()), int((accepted & neg).sum())
                        fn, tn = int((~accepted & pos).sum()), int((~accepted & neg).sum())
                        ties = int((accepted & ~(pos | neg)).sum())
                        p, n = int(pos.sum()), int(neg.sum())
                        m = int(accepted.sum())
                        auc = None
                        if p and n and score is not None:
                            ranks = rankdata(score[pos | neg])
                            auc = float((ranks[pos[pos | neg]].sum() - p*(p+1)/2) / (p*n))
                        report.append(dict(
                            scope=scope, endpoint=endpoint, baseline=ref, pool=pool_type, rule=rule,
                            decisions=len(pool), accepted=m, accepted_positive=tp, accepted_negative=fp,
                            accepted_tie=ties, rejected_beneficial=fn, rejected_harmful=tn,
                            rejected_tie=len(pool) - m - fn - tn, auroc_strict_sign=auc,
                            precision=tp/m if m else None, recall=tp/p if p else None,
                            harmful_per_decision=fp/len(pool), harmful_among_accepted=fp/m if m else None,
                            deployed_mean_gain_pp=mean(np.where(accepted, delta, 0.0))))
    save_csv(OUT / "threshold_evaluation.csv", report)
    return report


def candidate_intervals(pairs, boot):
    rows = []
    for p in pairs:
        target, donor = p["target"], p["donor"]
        for endpoint in ENDPOINTS:
            metric = 1 if endpoint == "ap50_95" else 0
            for ref in REFERENCES:
                baseline = boot[target]["source" if ref == "source" else target][1:, metric]
                effect = 100 * (boot[target][donor][1:, metric] - baseline)
                rows.append(dict(target=target, donor=donor, baseline=ref, endpoint=endpoint,
                                 estimate_pp=p[f"{endpoint}_gain_vs_{ref}_pp"], **interval(effect)))
    save_csv(OUT / "candidate_intervals.csv", rows)
    return rows


def main():
    pairs, measurements = tables()
    boot = boot_arrays()
    rank_intervals = rankings(pairs, boot)
    policy, policy_intervals = decisions(pairs, boot)
    threshold_rows = threshold(pairs)
    candidates = candidate_intervals(pairs, boot)
    result = rank_intervals["all"]["ap50_95_gain_vs_source_pp"]["average_target"]
    lower, upper = result["lower"], result["upper"]
    verdict = ("contradicted in these grids" if upper < 0 else
               "supported in these grids" if lower > 0 else "inconclusive")
    save_json(OUT / "bootstrap_intervals.json", dict(
        design=read_json(OUT / "measurement_verification.json"), ranking=rank_intervals,
        policies=policy_intervals, comparisons=candidates,
        conditioning="Conditional on these target acquisitions, descriptors and donor bank."))
    save_json(OUT / "summary.json", dict(
        verdict=verdict, primary=result, ranking=rank_intervals, policy=policy,
        threshold=threshold_rows, evals=len(measurements), directed_pairs=len(pairs),
        targets=len(TARGETS), independent_event_blocks=len({event(t) for t in TARGETS}),
        same_event_pairs=sum(p["same_event"] for p in pairs), orders=SEEDS, step=8,
        output_score_sha256=digest(OUT / "frozen_scores.csv")))
    print("Primary H1", verdict, result, flush=True)


if __name__ == "__main__":
    main()
