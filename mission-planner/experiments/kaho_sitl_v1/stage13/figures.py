"""Render all figures as PNG and vector PDF from verified tables."""
import os

from inputs import CUTOFF, DONORS, OUT, TARGETS, TITLES, read_csv, read_json

os.environ.setdefault("MPLCONFIGDIR", str(OUT / "matplotlib_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np


DIRECTORY = OUT / "figures"
PALETTE = ["#0072B2", "#009E73", "#D55E00", "#9C4C85", "#806000", "#5A6273"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
BLUE = "#0072B2"
RED = "#B24C34"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.facecolor": "white"})


def save(fig, filename):
    fig.savefig(DIRECTORY / f"{filename}.png", dpi=270, bbox_inches="tight")
    fig.savefig(DIRECTORY / f"{filename}.pdf", bbox_inches="tight", metadata={"Creator": "KAHO Stage 13"})
    plt.close(fig)


def scatter(pairs):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, layout="constrained")
    for ax, ref, title in zip(axes, ("source", "own"), ("California source reference", "Own adapter reference")):
        for t, color, marker in zip(TARGETS, PALETTE, MARKERS):
            rows = [p for p in pairs if p["target"] == t]
            ax.scatter([float(p["K"]) for p in rows],
                       [float(p[f"ap50_95_gain_vs_{ref}_pp"]) for p in rows],
                       color=color, marker=marker, s=35, label=TITLES[t], linewidth=.45, edgecolor="white")
        ax.axhline(0, color="#42464D", linewidth=.7)
        ax.axvline(CUTOFF, color="#767B86", linestyle="--", linewidth=.8, label="Frozen cutoff")
        ax.set(xscale="log", xlabel="Compatibility K", ylabel="AP50–95 gain (pp)", title=title)
        ax.grid(axis="y", alpha=.2)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False, fontsize=8, ncols=4)
    save(fig, "01_compatibility_vs_gain")


def matrices(pairs):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 5.0), layout="constrained")
    for j, (ax, key, title) in enumerate(zip(
            axes, ["K", "ap50_95_gain_vs_source_pp", "ap50_95_gain_vs_own_pp"],
            ["Compatibility (log₁₀ K)", "Gain vs source (pp)", "Gain vs own (pp)"])):
        matrix = np.full((len(DONORS), len(TARGETS)), np.nan)
        for p in pairs:
            raw = float(p[key])
            matrix[DONORS.index(p["donor"]), TARGETS.index(p["target"])] = np.log10(raw) if j == 0 else raw
        maximum = float(np.nanmax(np.abs(matrix)))
        color = plt.colormaps["viridis" if j == 0 else "RdBu"].copy()
        color.set_bad("#E8E9EC")
        norm = Normalize(-8.2, 0) if j == 0 else TwoSlopeNorm(vmin=-maximum, vcenter=0, vmax=maximum)
        mesh = ax.pcolormesh(matrix, cmap=color, norm=norm, edgecolors="white", linewidth=.7)
        for (y, x), v in np.ndenumerate(matrix):
            if not np.isfinite(v):
                continue
            rgba = color(norm(v))
            luminance = .2126*rgba[0] + .7152*rgba[1] + .0722*rgba[2]
            ax.text(x+.5, y+.5, f"{v:.1f}" if j == 0 else f"{v:+.02f}", ha="center", va="center",
                    fontsize=7.5, color="black" if luminance > .52 else "white")
        ax.set(xticks=np.arange(len(TARGETS))+.5, yticks=np.arange(len(DONORS))+.5, title=title)
        ax.set_xticklabels([TITLES[t] for t in TARGETS], rotation=48, ha="right")
        ax.set_yticklabels([TITLES[t] if not j else "" for t in DONORS])
        ax.invert_yaxis()
        ax.tick_params(length=0)
        bar = fig.colorbar(mesh, ax=ax, orientation="horizontal", fraction=.05, pad=.05)
        bar.solids.set_rasterized(False)
    axes[0].set_ylabel("Donor grid")
    save(fig, "02_donor_target_matrices")


def ranking(summary, rows):
    fig, ax = plt.subplots(figsize=(7.6, 4.1), layout="constrained")
    for offset, scope, style, color in [
        (-.13, "all", "o", BLUE), (.13, "exclude_same_event", "s", RED),
    ]:
        part = [r for r in rows if (r["scope"], r["endpoint"], r["baseline"]) == (scope, "ap50_95", "source")]
        pooled = summary["ranking"][scope]["ap50_95_gain_vs_source_pp"]["average_target"]
        for j, r in enumerate(part + [{**pooled, "spearman": pooled["estimate"]}]):
            estimate, lo, hi = [float(r[k]) for k in ("spearman", "lower", "upper")]
            ax.hlines(j+offset, lo, hi, color=color, linewidth=1.2)
            ax.scatter(estimate, j+offset, marker=style, color=color, s=23,
                       label={"all": "All external donors", "exclude_same_event": "Exclude within-Harvey"}[scope]
                       if j == 0 else None, zorder=3)
    ax.axvline(0, color="#42464D", linewidth=.8)
    ax.set(yticks=np.arange(7), yticklabels=[TITLES[t] for t in TARGETS] + ["Equal-target mean"],
           xlim=(-1.02, 1.02), xlabel="Spearman ρ with paired 95% interval")
    ax.invert_yaxis()
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    save(fig, "03_per_target_ranking")


def policies(summary, uncertainty):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.9), sharey=True, layout="constrained")
    methods = ["No transfer", "Keep own", "Uniform random", "Cosine", "Euclidean",
               "Frechet", "MMD", "KAHO KL", "KAHO cutoff", "External oracle"]
    for ax, ref in zip(axes, ("source", "own")):
        table = {r["policy"]: r for r in summary["policy"] if r["scope"] == "all" and r["baseline"] == ref}
        for j, method in enumerate(methods):
            center = table[method]["gain_pp"]
            bounds = uncertainty["policies"]["all"][ref][method]["gain_pp"]
            color = BLUE if method.startswith("KAHO") else "#5C6473"
            ax.hlines(j, bounds["lower"], bounds["upper"], color=color, linewidth=1.2)
            ax.scatter(center, j, color=color, s=25, zorder=3)
        ax.axvline(0, color="#55585C", linewidth=.7)
        ax.set(xlabel="Mean AP50–95 gain (pp)", title={"source": "California source", "own": "Own adapter"}[ref],
               yticks=np.arange(len(methods)), yticklabels=methods)
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    save(fig, "04_policy_comparison")


def outcomes(pairs, threshold):
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for j, ref in enumerate(("source", "own")):
        values = np.array([float(p[f"ap50_95_gain_vs_{ref}_pp"]) for p in pairs])
        counts = [(values > 0).sum(), (values < 0).sum(), (values == 0).sum()]
        start = 0
        for count, color, label in zip(counts, [BLUE, RED, "#9B9EA4"], ["Positive", "Negative", "Tie"]):
            ax.barh(j, count, left=start, color=color, label=label if j == 0 else None)
            if count:
                ax.text(start+count/2, j, str(count), ha="center", va="center", color="white")
            start += count
    ax.set(xlabel="Order-averaged donor–target pairs", yticks=[0, 1],
           yticklabels=["Relative to source", "Relative to own"], xlim=(0, 42))
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.14), ncols=3, frameon=False)
    save(fig, "05_transfer_outcomes")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.2), sharey=True, layout="constrained")
    for ax, ref, title in zip(axes, ("source", "own"), ("California source reference", "Own adapter reference")):
        r = next(row for row in threshold if row["scope"] == "all" and row["endpoint"] == "ap50_95"
                 and row["baseline"] == ref and row["pool"] == "all directed pairs"
                 and row["rule"] == "absolute cutoff")
        labels = ["Accepted", "Rejected"]
        positive = [r["accepted_positive"], r["rejected_beneficial"]]
        negative = [r["accepted_negative"], r["rejected_harmful"]]
        for i, (p, n) in enumerate(zip(positive, negative)):
            ax.bar(i, p, color=BLUE, label="Beneficial" if i == 0 else None)
            ax.bar(i, n, bottom=p, color=RED, label="Harmful" if i == 0 else None)
            ax.text(i, p/2, str(p), ha="center", va="center", color="white")
            ax.text(i, p+n/2, str(n), ha="center", va="center", color="white")
        ax.set(xticks=[0,1], xticklabels=labels, title=title)
    axes[0].set_ylabel("Order-averaged donor–target pairs")
    axes[1].legend(loc="upper left", frameon=False)
    save(fig, "06_threshold_acceptance")


def sensitivity():
    cap_results = OUT / "secondary_ap300" / "ranking_comparison.csv"
    descriptor_results = OUT / "secondary_descriptor_specification.json"
    fig, grid = plt.subplots(2, 2, figsize=(10.5, 7.6), layout="constrained")
    axes = grid.ravel()
    prefixes = read_csv(OUT / "secondary_checkpoint_age.csv")
    for t, color, marker in zip(TARGETS, PALETTE, MARKERS):
        rows = [r for r in prefixes if r["target"] == t]
        axes[0].plot([int(r["step"]) for r in rows], [float(r["spearman"]) for r in rows],
                     color=color, marker=marker, label=TITLES[t], linewidth=1, markersize=4)
    axes[0].axhline(0, color="0.45", linewidth=.7)
    axes[0].set(xticks=[2, 4, 8], xlabel="Donor checkpoint step", ylabel="Spearman ρ",
                ylim=(-1.02, 1.02), title="Checkpoint prefixes")
    axes[0].legend(frameon=False, fontsize=7.5, ncols=2)
    spans = [r for r in read_csv(OUT / "secondary_descriptor_spans.csv") if r["donor"] == "hurricane-matthew"]
    for j, r in enumerate(spans):
        axes[1].hlines(j, float(r["D_min"]), float(r["D_max"]), color=RED, linewidth=1.2)
        axes[1].scatter(float(r["D_sym"]), j, color=RED, s=24)
    axes[1].set(xlabel="Symmetric KL divergence", title="Matthew donor, one original deleted",
                yticks=np.arange(len(spans)), yticklabels=[TITLES[r["target"]] for r in spans], xscale="log")
    axes[1].set_xticks([5000, 10000, 20000, 40000], ["5,000", "10,000", "20,000", "40,000"])
    axes[1].tick_params(axis="x", which="minor", labelbottom=False)
    if cap_results.exists():
        rows = read_csv(cap_results)
        ax = axes[2]
        for j, r in enumerate(rows):
            a, b = float(r["spearman_ap100"]), float(r["spearman_ap300"])
            ax.plot([a,b], [j,j], color=".65", linewidth=.8)
            ax.scatter(a, j, color=BLUE, s=26, label="AP100" if j == 0 else None)
            ax.scatter(b, j, color=RED, marker="x", s=29, label="AP300" if j == 0 else None)
        ax.axvline(0, color=".45", linewidth=.7)
        ax.set(xlabel="Spearman ρ", title="Detection cap diagnostic",
               yticks=np.arange(len(rows)), yticklabels=[TITLES[r["target"]] for r in rows],
               xticks=[-.6, -.4, -.2, 0, .2])
        ax.invert_yaxis()
        ax.legend(frameon=False, fontsize=8)
    else:
        axes[2].set_visible(False)
    if descriptor_results.exists():
        values = read_json(descriptor_results)
        keys = list(values)
        spec_names = {"primary": "Primary", "floor_1e-7": "Floor 10⁻⁷", "floor_1e-5": "Floor 10⁻⁵",
                      "layer4_128d": "Layer 4, 128d", "layer6_256d": "Layer 6, 256d",
                      "layer9_512d": "Layer 9, 512d", "full_covariance_OAS": "OAS covariance",
                      "visdrone_backbone": "VisDrone backbone"}
        ax = axes[3]
        ax.axvline(0, color=".45", linewidth=.7)
        for j, key in enumerate(keys):
            ax.hlines(j, 0, values[key], color=".6", linewidth=.9)
            ax.scatter(values[key], j, color=BLUE if key == "primary" else RED, s=24)
        ax.set(xlabel="Equal-target Spearman ρ", title="Descriptor reranking",
               yticks=np.arange(len(keys)), yticklabels=[spec_names[k] for k in keys],
               xticks=[-.2, -.15, -.1, -.05, 0])
        ax.invert_yaxis()
    else:
        axes[3].set_visible(False)
    save(fig, "07_sensitivity")


def main():
    DIRECTORY.mkdir(exist_ok=True)
    summary = read_json(OUT / "summary.json")
    pairs = read_csv(OUT / "compatibility_vs_gain.csv")
    scatter(pairs)
    matrices(pairs)
    ranking(summary, read_csv(OUT / "ranking_metrics.csv"))
    policies(summary, read_json(OUT / "bootstrap_intervals.json"))
    outcomes(pairs, summary["threshold"])
    sensitivity()
    print("Seven PNG and seven vector PDF figures", flush=True)


if __name__ == "__main__":
    main()
