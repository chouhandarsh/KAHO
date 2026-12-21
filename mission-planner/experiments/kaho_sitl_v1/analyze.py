"""Analyze donor rankings and transfer decisions, clustered by acquisition event."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import DEFAULT_RUN, read_csv, read_json, save_csv, save_json


def group(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    return groups


def average_ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def spearman(x, y):
    a, b = average_ranks(x), average_ranks(y)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.clip(np.corrcoef(a, b)[0, 1], -1, 1))


def score(block):
    by_k = sorted(block, key=lambda r: (-r["K_Bk"], r["donor"]))
    top = by_k[0]
    chosen = {
        "keep": [],
        "expected_random": block,
        "newest": [min(block, key=lambda r: (-r["archived_package_timestamp_ns"], r["donor"]))],
        "highest_K": [top],
        "threshold_only": [top] if top["absolute_threshold_pass"] else [],
        "positive_DeltaK_diagnostic": [top] if top["diagnostic_eligible"] else [],
    }
    best = max(block, key=lambda r: r["DeltaAP_pp"])
    optimum = max(0., best["DeltaAP_pp"])
    chosen["oracle"] = [best] if optimum > 0 else []
    result = []
    for policy, selection in chosen.items():
        gains = np.array([r["DeltaAP_pp"] for r in selection])
        gain = float(gains.mean()) if len(gains) else 0.
        result.append(dict(
            site=top["site"], target=top["target"], handoff=top["handoff"], receiver=top["receiver"],
            policy=policy, selected="|".join(r["donor"] for r in selection),
            transfer=float(bool(selection)), harm=float((gains < 0).mean()) if len(gains) else 0.,
            zero_transfer=float((gains == 0).mean()) if len(gains) else 0.,
            gain_pp=gain, regret_pp=optimum-gain,
        ))
    return result


def audit_numeric(row):
    for field in ("K_Bk", "K_own", "DeltaK", "DeltaAP_pp", "AP_own", "AP_after"):
        row[field] = float(row[field])
    row["archived_package_timestamp_ns"] = int(row["archived_package_timestamp_ns"])
    for field in ("absolute_threshold_pass", "diagnostic_eligible"):
        if row[field] not in {"True", "False"}:
            raise ValueError(f"Invalid Boolean: {field}")
        row[field] = row[field] == "True"
    return row


class Bootstrap:
    def __init__(self, sites, draws, seed):
        self.sites = sites
        rng = np.random.default_rng(seed)
        self.draw = rng.integers(0, len(sites), size=(draws, len(sites)))

    def interval(self, estimate, draws, *, valid_sites):
        available = draws[np.isfinite(draws)]
        band = np.quantile(available, [.025, .975]).tolist() if valid_sites > 1 and len(available) else [None, None]
        return dict(estimate=None if not np.isfinite(estimate) else float(estimate),
                    lower=band[0], upper=band[1], sites=valid_sites, finite_replicates=len(available))

    def scalar(self, values):
        x = np.asarray([values.get(site, np.nan) for site in self.sites])
        replicates = x[self.draw]
        finite = np.isfinite(replicates).sum(axis=1)
        draws = np.divide(np.nansum(replicates, axis=1), finite,
                          out=np.full(len(replicates), np.nan), where=finite != 0)
        return self.interval(np.nanmean(x) if np.isfinite(x).any() else np.nan, draws,
                             valid_sites=int(np.isfinite(x).sum()))

    def conditional(self, harm, transfer):
        a = np.array([harm[k] for k in self.sites])
        b = np.array([transfer[k] for k in self.sites])
        numer, denom = a[self.draw].sum(axis=1), b[self.draw].sum(axis=1)
        draws = np.divide(numer, denom, out=np.full(len(numer), np.nan), where=denom > 0)
        return self.interval(a.sum()/b.sum() if b.sum() else np.nan, draws,
                             valid_sites=int((b > 0).sum()))


def analyze(rows, draws, seed, restrict=False):
    if restrict:
        rows = [r for r in rows if r["site"] != r["donor_site"]]
    blocks = group(rows, "site", "target", "handoff", "receiver")
    bootstrap = Bootstrap(sorted({r["site"] for r in rows}), draws, seed)
    ranks, decisions = [], []
    for (site, target, handoff, state), values in blocks.items():
        if len({r["donor"] for r in values}) != len(values):
            raise ValueError("Duplicate donor in decision")
        x, y = [r["DeltaK"] for r in values], [r["DeltaAP_pp"] for r in values]
        ranks.append(dict(site=site, target=target, handoff=handoff, receiver=state,
                          donors=len(values), rho=spearman(x, y),
                          score_ties=len(values)-len(set(x)), outcome_ties=len(values)-len(set(y)),
                          top_K_ties=sum(r["K_Bk"] == max(v["K_Bk"] for v in values) for r in values)))
        decisions.extend(score(values))
    rank_values = {}
    for (site,), local in group(ranks, "site").items():
        values = [r["rho"] for r in local if r["rho"] is not None]
        if values:
            rank_values[site] = float(np.mean(values))
    rank_result = bootstrap.scalar(rank_values)
    rank_result.update(groups=len(ranks), defined_groups=sum(r["rho"] is not None for r in ranks),
                       fraction_defined=sum(r["rho"] is not None for r in ranks)/len(ranks),
                       event_values=rank_values)
    lower, upper = rank_result["lower"], rank_result["upper"]
    rank_result["verdict"] = ("untested" if rank_result["estimate"] is None else
                              "inconclusive" if lower is None or lower <= 0 <= upper else
                              "supported" if lower > 0 else "contradicted")
    summaries, contrasts = [], []
    for state in ("combined", "fresh", "adapted"):
        selected = [r for r in decisions if state == "combined" or r["receiver"] == state]
        policy_groups = group(selected, "policy")
        means = {}
        measures = ("gain_pp", "transfer", "harm", "regret_pp", "zero_transfer")
        for (policy,), by_policy in policy_groups.items():
            site_means = {
                field: {site: float(np.mean([r[field] for r in local]))
                        for (site,), local in group(by_policy, "site").items()}
                for field in measures
            }
            means[policy] = site_means
            record = dict(receiver=state, policy=policy, decisions=len(by_policy),
                          site_count=len(bootstrap.sites))
            statistics = {field: bootstrap.scalar(site_means[field]) for field in measures}
            statistics["harm_among_transfers"] = bootstrap.conditional(site_means["harm"], site_means["transfer"])
            for field, interval in statistics.items():
                for key in ("estimate", "lower", "upper"):
                    record[f"{field}_{key}"] = interval[key]
            summaries.append(record)
        for baseline in ("highest_K", "threshold_only"):
            for field in ("gain_pp", "harm", "transfer", "regret_pp"):
                test = means["positive_DeltaK_diagnostic"][field]
                ref = means[baseline][field]
                contrasts.append(dict(receiver=state, baseline=baseline, measure=field,
                                      **bootstrap.scalar({site: test[site]-ref[site] for site in test})))
    return rank_result, ranks, decisions, summaries, contrasts


def plot(folder, rows, result, policies):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    sites = sorted({r["site"] for r in rows})
    palette = dict(zip(sites, plt.get_cmap("tab10").colors))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    for ax, receiver in zip(axes, ("fresh", "adapted")):
        for site in sites:
            local = [r for r in rows if r["site"] == site and r["receiver"] == receiver]
            ax.scatter([r["DeltaK"] for r in local], [r["DeltaAP_pp"] for r in local],
                       s=19, alpha=.56, color=palette[site], label=site)
        ax.axhline(0, color="#666666", linewidth=.7)
        ax.axvline(0, color="#666666", linewidth=.7)
        ax.set(title=f"{receiver.capitalize()} receiver", xlabel="Donor K minus own K")
    axes[0].set_ylabel("AP50–95 gain (percentage points)")
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle("Frozen xBD satellite replay")
    fig.tight_layout()
    fig.savefig(folder / "donor_scatter.png", dpi=170)
    fig.savefig(folder / "donor_scatter.pdf")
    plt.close(fig)

    site_rhos = result["event_values"]
    if site_rhos:
        fig, ax = plt.subplots(figsize=(7.5, 3.3))
        names = list(site_rhos)
        ax.axvline(0, color="#666666", linewidth=.7)
        ax.scatter(list(site_rhos.values()), np.arange(len(names)), color="#315677", label="Event means")
        if result["lower"] is not None:
            at = len(names)
            ax.plot([result["lower"], result["upper"]], [at, at], color="#B85837", linewidth=2)
            ax.scatter(result["estimate"], at, color="#B85837")
            names.append("Equal-event mean and 95% interval")
        ax.set(yticks=np.arange(len(names)), yticklabels=names, xlabel="Spearman rho", xlim=(-1, 1))
        fig.tight_layout()
        fig.savefig(folder / "site_ranking.png", dpi=170)
        plt.close(fig)

    names = ("keep","expected_random","newest","highest_K","threshold_only","positive_DeltaK_diagnostic","oracle")
    labels = ("Keep","Expected random","Newest","Highest K","Absolute cutoff","+ own score","Offline oracle")
    by = {(r["receiver"],r["policy"]):r for r in policies}
    fig,axes=plt.subplots(1,2,figsize=(9,4.3),sharey=True)
    for ax,state in zip(axes,("fresh","adapted")):
        for y,name in enumerate(names):
            row=by[state,name]
            ax.scatter(row["gain_pp_estimate"],y,color="#315677",zorder=3)
            if row["gain_pp_lower"] is not None:
                ax.plot([row["gain_pp_lower"],row["gain_pp_upper"]],[y,y],color="#315677",linewidth=1.5)
        ax.axvline(0,color="#666666",linewidth=.7)
        ax.set(title=f"{state.capitalize()} receiver",xlabel="AP50–95 gain (percentage points)",
               yticks=list(range(len(names))),yticklabels=labels)
    axes[0].invert_yaxis()
    fig.suptitle("Frozen satellite policies and paired event intervals")
    fig.tight_layout()
    fig.savefig(folder/"policy_gains.png",dpi=170)
    plt.close(fig)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args.add_argument("--scope", choices=("smoke", "all"), default="all")
    args.add_argument("--verified-accelerated",action="store_true")
    options = args.parse_args()
    if options.verified_accelerated and options.scope != "all":
        args.error("The accelerated archive verification is only available for full scope")
    name="satellite_smoke" if options.scope=="smoke" else (
        "satellite_h1_exact" if options.verified_accelerated else "satellite_h1")
    folder = options.run.resolve() / name
    rows = [audit_numeric(row) for row in read_csv(folder / "donor_matrix.csv")]
    result, ranks, decisions, policies, contrasts = analyze(rows, 2000, 12017)
    sensitivity = analyze(rows, 2000, 12017, restrict=True)
    save_csv(folder / "rank_groups.csv", ranks)
    save_csv(folder / "site_ranking.csv", [dict(site=k, mean_rho=v) for k, v in result["event_values"].items()],
             ["site", "mean_rho"])
    save_csv(folder / "decisions.csv", decisions)
    save_csv(folder / "policy_summary.csv", policies)
    save_csv(folder / "policy_contrasts.csv", contrasts)
    save_csv(folder / "sensitivity_policy_summary.csv", sensitivity[3])
    save_json(folder / "ranking.json", dict(primary=result, exclude_within_event=sensitivity[0], seed=12017, draws=2000))
    plot(folder, rows, result, policies)
    print(result, flush=True)


if __name__ == "__main__":
    main()
