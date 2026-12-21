"""Evaluate distributions without fitting any parameter to Florence."""
import csv
import json
import logging

import numpy as np

from kaho_similarity import compatibility, describe, symmetric_kl

PAIRS = ((0, 1, "A vs B"), (0, 2, "A vs Florence"), (1, 2, "B vs Florence"))


def csv_write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def metrics(groups, cfg, seed):
    stats = [describe(x) for x in groups]
    out = []
    eps = cfg["eps"]
    for i, j, label in PAIRS:
        d = symmetric_kl(stats[i], stats[j], eps)
        mu, v = stats[i]
        nu, w = stats[j]
        vf, wf = np.maximum(v, eps), np.maximum(w, eps)
        mean_terms = (mu - nu)**2 * (1 / vf + 1 / wf) / 4
        var_terms = (vf / wf + wf / vf - 2) / 4
        np.testing.assert_allclose((mean_terms+var_terms).sum(), d, rtol=1e-12)
        out.append(dict(design="matched" if seed else "full", sampling_seed=seed or "",
                        comparison=label, n_left=len(groups[i]), n_right=len(groups[j]),
                        d=cfg["feature_dim"], eps=eps, tau=cfg["tau"], D_sym=d,
                        K=compatibility(d, cfg["tau"]), D_mean=float(mean_terms.sum()),
                        D_variance=float(var_terms.sum()), max_dimension_share=float((mean_terms+var_terms).max()/d) if d else 0.,
                        floored_left=int((v < eps).sum()), floored_right=int((w < eps).sum())))
    return out


def bootstrap(panels, flood, cfg):
    """Shared target and shared control arms must stay paired within each replicate."""
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    n, m = len(flood), len(panels)
    reps = np.empty((cfg["bootstrap_reps"], 3))
    for it in range(len(reps)):
        target = describe(flood[rng.integers(n, size=n)])
        which = rng.integers(m, size=m)
        scores = {}
        for i in np.unique(which):
            a, b = panels[i]
            stats = [describe(a[rng.integers(n, size=n)]), describe(b[rng.integers(n, size=n)]), target]
            scores[i] = [compatibility(symmetric_kl(stats[u], stats[v], cfg["eps"]), cfg["tau"])
                         for u, v, _ in PAIRS]
        reps[it] = np.mean([scores[i] for i in which], axis=0)
    return reps


def secondary_control(panels, flood, cfg, out):
    """Exploratory within-Florence sanity check using only existing DESC_B images."""
    n = len(flood)//2
    if 2*n != len(flood) or n < 2:
        raise ValueError("An even number of at least four images is needed")
    rows = []
    for seed, (a, b) in zip(cfg["panel_seeds"], panels):
        rng = np.random.default_rng([seed, 16])
        f1, f2 = np.split(rng.permutation(flood), 2)
        data = [rng.permutation(a)[:n], rng.permutation(b)[:n], f1, f2]
        params = [describe(x) for x in data]
        for i, j, label in ((0, 1, "A vs B"), (2, 3, "Florence 1 vs Florence 2"),
                            (0, 2, "A vs Florence 1"), (0, 3, "A vs Florence 2"),
                            (1, 2, "B vs Florence 1"), (1, 3, "B vs Florence 2")):
            d = symmetric_kl(params[i], params[j], cfg["eps"])
            rows.append(dict(sampling_seed=seed, comparison=label, n_per_side=n, D_sym=d,
                             K=compatibility(d, cfg["tau"])))
    csv_write(out / "within_florence_control.csv", rows)
    k = np.array([r["K"] for r in rows]).reshape(len(panels), 6)
    return dict(n=n, california=k[:, 0].mean(), florence=k[:, 1].mean(), cross=k[:, 2:].mean(),
                all_cross_below_both=int(np.sum(k[:, 2:].max(axis=1) < k[:, :2].min(axis=1))))


def analyze(rows, x, cfg, out):
    roles = np.array([r["role"] for r in rows])
    seeds = np.array([r["panel"] or 0 for r in rows], dtype=int)
    a, b, flood = [x[roles == name] for name in ("CA_A", "CA_B", "DESC_B")]
    table = metrics((a, b, flood), cfg, None)
    panels = []
    for seed in cfg["panel_seeds"]:
        pair = tuple(x[(roles == role) & (seeds == seed)] for role in ("CA_A", "CA_B"))
        if any(len(g) != cfg["descriptor_n"] for g in (*pair, flood)):
            raise RuntimeError("Matched samples have different sizes")
        panels.append(pair)
        table.extend(metrics((*pair, flood), cfg, seed))
    csv_write(out / "similarity.csv", table)
    scores = np.array([r["K"] for r in table[3:]]).reshape(-1, 3)
    ds = np.array([r["D_sym"] for r in table[3:]]).reshape(-1, 3)
    if scores.max() < 1e-6 or np.ptp(scores) < 1e-6:
        raise ArithmeticError("K scores collapsed. Inspect distances before continuing.")
    reps = bootstrap(panels, flood, cfg)
    gaps = reps[:, 0]-reps[:, 1:].mean(axis=1)
    np.savez_compressed(out / "resamples.npz", K=reps, paired_gap=gaps)
    summary = dict(matched_within_D=ds[:, 0].mean(), matched_cross_D=ds[:, 1:].mean(),
                   matched_D_ratio=ds[:, 1:].mean()/ds[:, 0].mean(),
                   matched_within_K=scores[:, 0].mean(), matched_cross_K=scores[:, 1:].mean(),
                   matched_K_gap=scores[:, 0].mean()-scores[:, 1:].mean(),
                   gap_percentiles_025_975=np.quantile(gaps, [.025, .975]).tolist(),
                   bootstrap_mean_gap=gaps.mean(), n_bootstrap=len(gaps),
                   matched_seeds_both_cross_lower=int((scores[:, 0] > scores[:, 1:].max(axis=1)).sum()),
                   mean_by_comparison={name: scores[:, idx].mean() for idx, (_, _, name) in enumerate(PAIRS)},
                   max_single_dimension_fraction=max(r["max_dimension_share"] for r in table),
                   max_floored_dimensions=max(max(r["floored_left"],r["floored_right"]) for r in table))
    summary["exploratory_control"] = secondary_control(panels, flood, cfg, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")
    logging.info("Paired diagnostic %s", summary)
    from similarity_plot import plot
    plot(a, b, flood, scores, cfg, out)
