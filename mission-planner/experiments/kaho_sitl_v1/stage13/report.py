"""Assemble the report after checking GPU, measurement, and publication outputs."""
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import platform
import sys

from PIL import Image
import pymupdf

from analyze import mean
from inputs import (ARCHIVE, ARMS, CONF, CUTOFF, HERE, LOCK, OUT, REPO, TARGETS, TITLES,
                    WORKSPACE, digest, metadata, name, read_csv, read_json, save_csv, save_json)
from freeze import validate_lock

FIGURES = ["01_compatibility_vs_gain", "02_donor_target_matrices", "03_per_target_ranking",
           "04_policy_comparison", "05_transfer_outcomes", "06_threshold_acceptance", "07_sensitivity"]


def verify_split(parents):
    sys.path.insert(0, str(REPO / "scripts"))
    from kaho_similarity import check_partition

    chosen = {r["parent_id"]: r for r in parents}
    prior = {r["parent_id"]: r["role"] for r in read_csv(REPO / "results" / "transfer" / "splits" / "parents.csv")}
    assert not chosen.keys() & prior.keys()
    originals = read_csv(REPO / "audit" / "xbd" / "parents.csv")
    assert chosen.keys() <= {r["parent_id"] for r in originals}
    for r in originals:
        pid = r["parent_id"]
        if pid in chosen:
            p = chosen[pid]
            assert all(r[k] == p[k] for k in ("event", "post_catalog", "post_rgb_sha256"))
            r["role"] = f"{p['domain']}/{p['split']}"
        else:
            r["role"] = f"prior/{prior.get(pid, 'reserved')}"
        for k in ("west", "south", "east", "north"):
            r[k] = float(r[k])
    check_partition(originals)
    return dict(originals_checked=len(originals), exact_prior_id_overlap=0,
                exact_cross_role_pixel_overlap=0, cross_role_footprint_envelope_overlap=0,
                counts=dict(Counter(f"{r['target']}/{r['split']}" for r in parents)))


def verify():
    _, parents, tiles = metadata()
    gpu = read_json(OUT / "gpu_verification.json")
    measure = read_json(OUT / "measurement_verification.json")
    secondary = read_json(OUT / "secondary_verification.json")
    summary = read_json(OUT / "summary.json")
    cap_dir = OUT / "secondary_ap300"
    ap300 = read_json(cap_dir / "summary.json")
    cap_reference = read_json(cap_dir / "reference_verification.json")
    alternate = read_json(OUT / "secondary_visdrone_verification.json")
    assert ap300["ap100_prefix_checks"] == 150 and cap_reference["source_blocks"] == TARGETS
    assert digest(OUT / "secondary_visdrone_embeddings.npz") == alternate["embeddings_sha256"]
    stage_score_hash = digest(OUT / "frozen_scores.csv")
    assert stage_score_hash == gpu["frozen_scores_sha256"] == measure["frozen_scores_sha256"]
    assert stage_score_hash == summary["output_score_sha256"]
    expected = {(t, d, s) for t in TARGETS for d, s in ARMS}
    replay = {(r["target"], r["model"], int(r["seed"])): r
              for r in read_csv(OUT / "replay_index.csv")}
    rows = {(r["target"], r["model"], int(r["order"])): r for r in read_csv(OUT / "all_evaluations.csv")}
    old_run = HERE.parent / "outputs" / "run_001"
    validate_lock(old_run)
    direct = {(r["target"], r["model"], int(r["seed"])): r
              for r in read_csv(old_run / "satellite_h1_exact" / "evaluations.csv")}
    assert set(replay) == set(rows) == set(direct) == expected
    max_error = 0.0
    for key, row in rows.items():
        r, archive = replay[key], direct[key]
        assert digest(OUT / "predictions" / name(*key)) == r["sha256"]
        assert digest(ARCHIVE / "predictions" / name(*key)) == r["reference_sha256"]
        assert r["reference_sha256"] == row["prediction_sha256"] == archive["prediction_sha256"]
        assert r["frozen_scores_sha256"] == stage_score_hash and r["bitwise_prediction_match"] == "True"
        for new, old in (("ap50", "map50"), ("ap50_95", "map50_95"), ("recall", "recall"),
                         ("tp", "tp"), ("precision", "precision")):
            if not row[new]:
                assert not archive[old] or float(archive[old]) == 0
                continue
            error = abs(float(row[new]) - float(archive[old]))
            max_error = max(error, max_error)
            assert error <= 1e-12
        assert int(row["tp"]) + int(row["fn"]) == int(row["labels"])
        assert int(row["tp"]) + int(row["fp"]) == int(archive["detections"])
    external = read_csv(OUT / "results.csv")
    assert len(external) == 126 and len({(r["target"], r["donor"], r["order"]) for r in external}) == 126
    assert sum(r["same_event"] == "True" for r in external) == 6
    cap_index = read_csv(cap_dir / "index.csv")
    assert len(cap_index) == 150
    for r in cap_index:
        key = r["target"], r["model"], int(r["order"])
        assert key in expected and r["ap100_prediction_prefix_exact"] == "True"
        assert digest(cap_dir / name(*key)) == r["sha256"]
    save_csv(OUT / "tiles.csv", tiles)
    assets, render = [], []
    for stem in FIGURES:
        folder = OUT / "figures"
        png, pdf = folder / f"{stem}.png", folder / f"{stem}.pdf"
        with Image.open(png) as im:
            im.verify()
        with pymupdf.open(pdf) as document:
            assert len(document) == 1
            page = document[0]
            paths = len(page.get_drawings())
            assert paths > 0 and page.get_text().strip() and not page.get_images()
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1.35, 1.35), alpha=False)
            im = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            im.thumbnail((550, 255))
            render.append(im)
            assets.append(dict(name=stem, png_sha256=digest(png), pdf_sha256=digest(pdf),
                               pdf_vector_paths=paths))
    canvas = Image.new("RGB", (1100, 1020), "white")
    for i, im in enumerate(render):
        canvas.paste(im, (i % 2 * 550 + (550-im.width)//2, i//2 * 255))
    canvas.save(OUT / "figure_preview.png")
    save_json(OUT / "verification.json", dict(
        gpu=gpu, measurement=measure, secondary=secondary,
        verified_at_utc=datetime.now(timezone.utc).isoformat(), split_geometry=verify_split(parents),
        frozen_stage12_lock_sha256=CONF["lock_sha256"],
        read_only_reference_manifest_sha256=digest(ARCHIVE / "inference.csv"),
        tile_manifest_sha256=digest(ARCHIVE / "tiles.csv"),
        source_checkpoint_sha256=digest(REPO / "checkpoints" / "source_building.pt"),
        run_001_direct_reference_count=len(direct), maximum_reference_metric_absolute_error=max_error,
        source_result_original_sha256=digest(REPO / "RESULTS.md"),
        ap300_reference=cap_reference, alternate_encoder=alternate,
        scripts_sha256={p.name: digest(p) for p in sorted(HERE.glob("*.py"))},
        figures=assets, platform=platform.platform(), cpu_python=platform.python_version(),
        software={p: version(p) for p in ("numpy", "scipy", "numba", "matplotlib", "pymupdf", "scikit-learn")}))
    summary["secondary_checks"] = dict(
        ap300=ap300, descriptor_rankings=read_json(OUT / "secondary_descriptor_specification.json"),
        checkpoint_ages=read_csv(OUT / "secondary_checkpoint_age.csv"),
        event_omissions=read_csv(OUT / "secondary_event_omission.csv"),
        descriptor_deletion_top_changes=secondary["deletion_top_donor_changes"])
    save_json(OUT / "summary.json", summary)
    assert len(parents) == 455
    print("Verified 150 replay and direct reference blocks, 460 tiles, 7 vector PDFs", flush=True)


def interval(row, digits=3):
    return f"[{row['lower']:+.{digits}f}, {row['upper']:+.{digits}f}]"


def estimate(row):
    return f"{row['estimate']:+.3f} {interval(row)}"


def publish():
    summary = read_json(OUT / "summary.json")
    boot = read_json(OUT / "bootstrap_intervals.json")
    primary = summary["primary"]
    same = summary["ranking"]["exclude_same_event"]["ap50_95_gain_vs_source_pp"]["average_target"]
    ranks = summary["ranking"]["all"]["ap50_95_gain_vs_source_pp"]
    pooled = ranks["pooled"]
    own_pooled = summary["ranking"]["all"]["ap50_95_gain_vs_own_pp"]["pooled"]
    ap50 = summary["ranking"]["all"]["ap50_gain_vs_source_pp"]["average_target"]
    policies = {(r["baseline"], r["policy"]): r for r in summary["policy"] if r["scope"] == "all"}
    kl, random = [policies["source", p] for p in ("KAHO KL", "Uniform random")]
    contrast = boot["policies"]["all"]["source"]["KAHO minus random"]
    kl_own = policies["own", "KAHO KL"]
    cutoff_own = policies["own", "KAHO cutoff"]
    threshold = [r for r in summary["threshold"] if r["scope"] == "all" and r["endpoint"] == "ap50_95"
                 and r["rule"] == "absolute cutoff"]
    ranking_rows = [r for r in read_csv(OUT / "ranking_metrics.csv") if
                    (r["scope"], r["endpoint"], r["baseline"]) == ("all", "ap50_95", "source")]
    omissions = read_csv(OUT / "secondary_donor_omission.csv")
    without_matthew = mean([float(r["spearman"]) for r in omissions if
                            r["omitted"] == "hurricane-matthew" or
                            (r["omitted"] == "none" and r["target"] == "hurricane-matthew")])
    exclusion = read_csv(OUT / "secondary_event_omission.csv")
    extra = read_csv(OUT / "secondary_checkpoint_age.csv")
    age_rhos = [mean([float(r["spearman"]) for r in extra if int(r["step"]) == step]) for step in (2, 4, 8)]
    m_to_m = next(r for r in read_csv(OUT / "secondary_descriptor_spans.csv")
                  if (r["donor"], r["target"]) == ("hurricane-matthew", "hurricane-michael"))
    measurement = read_json(OUT / "measurement_verification.json")
    cap = read_json(OUT / "secondary_ap300" / "summary.json")
    densest = {r["target"]: r for r in cap["by_target"]}
    mexico, palu = (densest[t] for t in ("mexico-earthquake", "palu-tsunami"))
    descriptor_settings = read_json(OUT / "secondary_descriptor_specification.json")
    descriptor_table = ["| Score diagnostic | Equal-target Spearman ρ |", "|---|---:|"]
    labels = {"primary": "Primary full 896-dimensional diagonal KL", "floor_1e-7": "Variance floor 10⁻⁷",
              "floor_1e-5": "Variance floor 10⁻⁵", "layer4_128d": "Layer 4, 128 features",
              "layer6_256d": "Layer 6, 256 features", "layer9_512d": "Layer 9, 512 features",
              "full_covariance_OAS": "Full covariance with OAS shrinkage",
              "visdrone_backbone": "Frozen VisDrone backbone only"}
    descriptor_table.extend(f"| {labels[s]} | {rho:+.3f} |" for s, rho in descriptor_settings.items())
    counts = measurement["geographic_groups"]
    events = [float(r["mean_spearman"]) for r in exclusion]
    policy_table = [
        "| Method | AP50–95 (%) | Gain vs source (pp) | Gain vs own (pp) | Top-1 hit | Top-3 hit | External oracle gap (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("No transfer", "Keep own", "Uniform random", "KAHO KL", "Cosine", "Euclidean",
                   "Frechet", "MMD", "KAHO cutoff", "External oracle"):
        s, o = policies["source", method], policies["own", method]
        hits = ["—" if s[k] is None else f"{s[k]:.1%}" for k in ("top1_hit", "top3_hit")]
        policy_table.append(f"| {method} | {100*s['ap50_95']:.4f} | {s['gain_pp']:+.4f} | "
                            f"{o['gain_pp']:+.4f} | {hits[0]} | {hits[1]} | {s['external_oracle_gap_pp']:+.4f} |")
    rankings = [
        "| Target | Groups | Spearman ρ | Paired 95% interval | Top K | Best AP | Regret (pp) |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for r in ranking_rows:
        t = r["target"]
        best = ", ".join(TITLES[k] for k in r["best_donors"].split("|"))
        rankings.append(f"| {TITLES[t]} | {counts[t]} | {float(r['spearman']):+.3f} | "
                        f"{interval(dict(lower=float(r['lower']), upper=float(r['upper'])))} | "
                        f"{TITLES[r['kaho_selected']]} | {best} | {float(r['regret_pp']):.4f} |")
    threshold_table = [
        "| Candidates | Reference | Accepted helpful | Accepted harmful | Rejected helpful | Rejected harmful | Harm / decisions | Harm / accepts | AUROC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in threshold:
        row = [r[k] for k in ("pool", "baseline", "accepted_positive", "accepted_negative",
                              "rejected_beneficial", "rejected_harmful")]
        row += [f"{r[k]:.1%}" for k in ("harmful_per_decision", "harmful_among_accepted")]
        row += [f"{r['auroc_strict_sign']:.3f}"]
        threshold_table.append("| " + " | ".join(map(str, row)) + " |")
    nl = "\n"
    text = f"""# Stage 13 held-out knowledge compatibility validation

**H1 is inconclusive.** Higher symmetric KL compatibility did not reliably rank donors by transfer gain. The equal-target mean Spearman correlation was **{estimate(primary)}** with two positive and four negative targets. Excluding both within-Harvey directions gave **{estimate(same)}**. All 2,000 draws were defined for both means.

## What was tested

The six held-out xBD grids represent five event blocks. Each target had seven external donors, including Midwest and Santa Rosa, whose target labels were reserved for calibration. The six grids were excluded from validation and have previously been analyzed in run_001. Each donor supplied three step-8 payloads. The evaluation comprises 126 external runs, 18 own-adapter runs and six source baselines across 460 TEST tiles and 14,567 building boxes. The paired inference inputs passed 150 bitwise replays on an RTX 5050 Laptop GPU. Each used a fresh California-trained YOLOv8s, frozen base parameters and buffers, strict adapter restoration and zero additional updates.

The diagonal Gaussian score used the original 896-dimensional bypassed features and population variances. With variance floor ε = 10⁻⁶ and temperature τ = 896, K = exp(−Dₛᵧₘ/896). For each dimension, let v and w be floored target and donor variances and let Δμ be the difference in their means. The dimension contributes [v/w + w/v − 2 + (Δμ)²(1/v + 1/w)]/4 to Dₛᵧₘ. The calculation matched the mean of the two directional KL divergences. Every donor and DESC_B descriptor used eight role-disjoint originals. The sealed score file includes all unrounded scores and distance diagnostics. No primary variances were floored and no K underflowed to zero. Symmetry holds for the same two descriptors. A reverse handoff compares a different ADAPT and DESC_B pair.

## H1 association

{nl.join(rankings)}

The primary estimand uses mean gain over the three adaptation orders before ranking donors within each target. Each target contributes one correlation. The paired bootstrap resampled spatial overlap groups within target and used the same draw of three orders across all competing models and grids. It recomputed COCO AP from matched detections and labels and then reranked gains. The intervals condition on these acquisitions, the donor bank and the descriptors. There were five event blocks and substantial reuse of donor histories.

The AP50 secondary endpoint gave {estimate(ap50)}. Pooled AP50–95 source-relative Spearman was {estimate(pooled)} and pooled Kendall τ-b was {ranks['pooled_kendall_tau_b']:+.3f}. The pooled switching correlation between ΔK and gain over own was {estimate(own_pooled)}. Pooled scores can reflect systematic differences between targets. Within each target, subtracting the same own compatibility or own AP from every donor leaves the donor ranks unchanged. The earlier run_001 estimate used a different aggregation and interval and remains historical.

## Donor selection

{nl.join(policy_table)}

The row for the cutoff represents retaining the reference named in its gain column if the top donor does not pass. Its absolute AP column uses the source-retention version. Uniform random is the exact expected value across each eligible pool. KAHO chose the empirically best external donor in one of six grids. Its regret was {kl['external_oracle_gap_pp']:.4f} pp versus {random['external_oracle_gap_pp']:.4f} pp for random. Its paired advantage over random was {contrast['estimate_pp']:+.4f} pp with a 95% interval of {interval(contrast, 4)} pp. The advantage is uncertain. Fréchet had the lowest observed regret among the prespecified similarity rules. The oracle used outcomes retrospectively.

Always using the top-K donor lost {abs(kl_own['gain_pp']):.4f} pp on average relative to keeping own and harmed four of six such decisions. The cutoff policy harmed two of six decisions and two of four accepted transfers against own. Requiring positive ΔK as well accepted zero switches, so harm per decision was zero and harm among accepted transfers was undefined.

## Frozen exploratory cutoff

ζ = {CUTOFF:.8f} came from two validation directions at τ = 896. It was applied without recalibration. Benefit and harm are strictly positive and strictly negative changes in AP50–95. The primary pair-mean comparisons had zero exact ties. AUROC compares strict gain signs. The top-candidate subset has only six decisions, so its AUROC is particularly sensitive to individual outcomes.

{nl.join(threshold_table)}

## Sensitivity and limitations

- The prespecified same-event sensitivity removed both within-Harvey transfers. The six-target estimate remained negative with an interval spanning zero. Omitting one target event block at a time gave equal-target means from {min(events):+.3f} to {max(events):+.3f}.
- Matthew produced no qualifying foreground regions across 24 adaptation updates. Its adapter still changed through the image-alignment path. It was the best donor for Harvey South and Michael despite low K. Matthew-to-Michael gained {float(m_to_m['gain_pp']):+.4f} pp vs source. Its Dₛᵧₘ was {float(m_to_m['D_sym']):,.0f} and ranged from {float(m_to_m['D_min']):,.0f} to {float(m_to_m['D_max']):,.0f} on single-original deletion. These changes affect descriptor distances while AP stays fixed. Across 384 perturbations, the top recommendation changed 14 times. Exploratory omission of Matthew as a donor while retaining all six targets shifted the primary point estimate to {without_matthew:+.3f}. None of those omissions alters the primary estimate or establishes a mechanism.
- Averaging the three order-specific scores and gains gave equal-target Spearman {age_rhos[0]:+.3f}, {age_rhos[1]:+.3f} and {age_rhos[2]:+.3f} at steps 2, 4 and 8. Step 2 uses two ADAPT originals and step 4 uses four, with the same eight target originals. These estimates combine descriptor sample size and checkpoint age. The earlier snapshots are secondary frozen GPU replays.
- AP100 leaves at least 2,266 densely packed buildings beyond the count limit across TEST. The theoretical recall ceiling from this cap is 75.51% in Mexico and 71.06% in Palu. The separate sensitivity used a cap of 300 in both inference and evaluation across all 150 blocks. Every top-100 prediction prefix matched and all six source AP300 evaluations agreed with direct COCOeval. Source AP rose from {100*mexico['source_AP100']:.2f}% to {100*mexico['source_AP300']:.2f}% in Mexico and from {100*palu['source_AP100']:.2f}% to {100*palu['source_AP300']:.2f}% in Palu. The equal-target correlation at AP300 was {cap['equal_target_spearman_ap300']:+.3f}. The primary analysis retains AP100.

The descriptor checks rerank the same measured step-8 outcomes. The layer checks use each existing feature scale separately. The floor perturbations use one decade around the fixed ε. The full covariance check uses OAS shrinkage and verifies its low-rank implementation against a dense calculation. The alternate encoder is the previously pinned VisDrone backbone. Its embeddings came from the same locked ADAPT and DESC_B originals, and the building detector produced every AP outcome. No diagnostic estimator calibrated a transfer rule or changed a primary setting.

{nl.join(descriptor_table)}

**Claim assessment.** H1 is inconclusive for within-target donor ranking. Top-K selection showed a small, uncertain gain over random and worse average AP than retaining the own adapter. The absolute threshold was weak for classifying helpful transfers across all tested pairs. The results motivate checking descriptor stability and independent signals of adapter utility, such as foreground coverage or unlabeled prediction consistency, with separate development and preregistered confirmation events. Evidence here applies to the tested xBD acquisitions and fixed AP100 methodology.

## Evidence

- [All directed evaluations](results.csv), [source and own baselines](baseline_metrics.csv), [pair means](compatibility_vs_gain.csv), [ranking and regret](ranking_metrics.csv)
- [Policy comparison](donor_selection_comparison.csv), [threshold outcomes](threshold_evaluation.csv), [candidate intervals](candidate_intervals.csv), [complete bootstrap](bootstrap_intervals.json)
- [Top-K harmful transfers](high_K_harmful_transfers.csv), [negative transfers](negative_transfers.csv), [descriptor sensitivity](secondary_descriptor_spans.csv), [descriptor specification](secondary_descriptor_specification_ranks.csv), [adaptation indicators](secondary_adaptation_indicators.csv), [AP300 diagnostic](secondary_ap300/ranking_comparison.csv)
- [Protocol](PROTOCOL.md), [verification](verification.json), [figures](figures/), [reproduction](README.md)
"""
    (OUT / "REPORT.md").write_text(text, encoding="utf-8")
    frozen = (LOCK / "PROTOCOL.md").read_bytes()
    execution = """

## Stage 13 execution record

The text above is the byte-preserved Stage 12 protocol. The locked configuration specifies
step 8, orders 1729, 2718 and 31415, 2,000 draws and seed 12017. The analysis uses the unrounded
cutoff 0.09604061945329001. Tests use native 512-pixel tiles and deterministic FP32 inference.

The primary statistic is the equal-target mean of within-target Spearman correlations against
source-relative AP50–95 gain. The own-relative analysis and the pooled statistics are reported
alongside it. Candidate differences use the same order-specific own comparator. Every model
uses the same sampled groups within a grid and the same order draw across candidate models and
grids. Score ties receive average ranks, prediction selection ties use the donor identifier,
and any exactly tied best donor counts as a hit. The sign classifications use exact gains.
Threshold AUROC uses strictly positive versus strictly negative gains with ties reported
separately. Precision at the stated confidence point and threshold rates remain undefined for
empty denominators. The bootstrap intervals are conditional on the locked donors, descriptors
and target acquisitions. The sensitivity excludes both Harvey directions while keeping all six
targets. Leave-one-event-out removes the target block and holds its remaining candidate pools
fixed. Earlier checkpoint ages and descriptor deletions are secondary checks.
The separate cap diagnostic applies 300 to both inference and evaluation. Feature-layer slices,
variance floors of 10⁻⁷ and 10⁻⁵, OAS covariance and pinned VisDrone backbone scores are
exploratory rerankings with the original AP100 outcomes. None changes the primary setup.
"""
    (OUT / "PROTOCOL.md").write_bytes(frozen + execution.encode("utf-8"))
    historical = (REPO / "RESULTS.md").read_bytes()
    stage = f"""

## Stage 13. Held-out multi-domain knowledge compatibility validation

**H1 is inconclusive.** The frozen step-8 protocol evaluated 126 transfers over 42 directed pairs in six grids spanning five event blocks. The order-averaged, equal-target Spearman correlation was **{estimate(primary)}** with a paired 95% percentile interval. Two targets were positive and four negative. Excluding within-Harvey handoffs gave **{estimate(same)}**.

The highest-compatibility donor was best on one of six grids. Its mean AP50–95 advantage over uniform random was {contrast['estimate_pp']:+.4f} pp {interval(contrast, 4)}. The mean gain vs frozen source was {kl['gain_pp']:+.4f} pp, and the mean gain relative to own adapters was {kl_own['gain_pp']:+.4f} pp. The exploratory threshold accepted 11 of 42 order-averaged candidates, with three harmful transfers against source and seven against own. GPU replay matched all 150 frozen prediction blocks exactly. Intervals condition on the tested acquisitions, descriptors and donor bank.

[Detailed report](results/h1_test/REPORT.md) | [Full transfer table](results/h1_test/results.csv) | [Ranking figure](results/h1_test/figures/03_per_target_ranking.pdf) | [Verification](results/h1_test/verification.json)
"""
    updated = WORKSPACE / "RESULTS.md"
    updated.write_bytes(historical + stage.encode("utf-8"))
    assert updated.read_bytes().startswith(historical)


if __name__ == "__main__":
    verify()
    publish()
