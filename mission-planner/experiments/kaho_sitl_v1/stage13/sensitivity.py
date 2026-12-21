"""Prespecified secondary checks using verified prior replay and frozen features."""
import sys

import numpy as np

from analyze import event, mean, spearman
from inputs import (DONORS, EPSILON, HERE, OUT, REPO, SEEDS, TARGETS, TAU, digest,
                    metadata, read_csv, read_json, save_csv, save_json)

sys.path.insert(0, str(REPO / "scripts"))
from kaho_similarity import compatibility, describe, symmetric_kl

AUDIT = HERE.parent / "audits" / "diagnostic_001" / "results"


def audited(filename):
    path = AUDIT / filename
    assert digest(path) == read_json(AUDIT / "audit_hashes.json")[f"results/{filename}"]
    return read_csv(path)


def rank(pool, gains, scores):
    return float(spearman([scores[d] for d in pool], [gains[d] for d in pool]))


def score(left, right):
    return compatibility(symmetric_kl(left, right, EPSILON), TAU)


def main():
    _, parents, _ = metadata()
    with np.load(REPO / "results" / "h1" / "h0.npz") as raw:
        vector = dict(zip(raw["ids"].tolist(), raw["features"]))
    roles = {(d, r): [p["parent_id"] for p in parents if p["domain"] == d and p["split"] == r]
             for d in DONORS for r in ("ADAPT", "DESC_B")}
    descriptors = {key: describe([vector[i] for i in ids]) for key, ids in roles.items()}
    payloads = read_csv(REPO / "results" / "h1" / "checkpoints.csv")
    packet = {}
    for p in payloads:
        d, s, step = p["domain"], int(p["seed"]), int(p["step"])
        contributors = p["contributors"].split("|")
        assert contributors == np.random.default_rng(s).permutation(roles[d, "ADAPT"])[:step].tolist()
        assert digest(REPO / p["payload"]) == p["sha256"]
        packet[d, s, step] = describe([vector[i] for i in contributors])
    primary = read_csv(OUT / "compatibility_vs_gain.csv")
    by_pair = {(r["target"], r["donor"]): r for r in primary}
    ap = {(r["target"], r["donor"], int(r["seed"]), int(r["step"])): r
          for r in audited("duration_ap.csv")}
    assert len(ap) == 432
    primary_measurements = read_csv(OUT / "all_evaluations.csv")
    source = {r["target"]: float(r["ap50_95"]) for r in primary_measurements if r["model"] == "source"}
    for r in primary_measurements:
        if r["model"] != "source":
            key = r["target"], r["model"], int(r["order"]), 8
            np.testing.assert_allclose(float(r["ap50_95"]), float(ap[key]["map50_95"]), atol=1e-12, rtol=0)
    by_age, ages = [], []
    for step in (2, 4, 8):
        for t in TARGETS:
            pool = [d for d in DONORS if d != t]
            gains, scores = {}, {}
            for d in pool:
                ss, gs = [], []
                for s in SEEDS:
                    row = ap[t, d, s, step]
                    if step != 8:
                        assert digest(AUDIT / row["file"]) == row["sha256"]
                    ss.append(score(packet[d, s, step], descriptors[t, "DESC_B"]))
                    gs.append(100 * (float(row["map50_95"]) - source[t]))
                gains[d], scores[d] = mean(gs), mean(ss)
                by_age.append(dict(step=step, target=t, donor=d, K=scores[d],
                                   gain_vs_source_pp=gains[d], gain_vs_own_pp=gains[d] -
                                   100*(mean([float(ap[t, t, s, step]["map50_95"]) for s in SEEDS]) - source[t])))
            best = min(pool, key=lambda d: (-scores[d], d))
            ages.append(dict(step=step, target=t, spearman=rank(pool, gains, scores), top_donor=best,
                             mean_external_gain_pp=mean(list(gains.values())), top_donor_gain_pp=gains[best]))
    save_csv(OUT / "secondary_checkpoint_age_pairs.csv", by_age)
    save_csv(OUT / "secondary_checkpoint_age.csv", ages)
    original = {(r["target"], r["donor"]): r
                for r in read_csv(REPO / "results" / "h1" / "sensitivity.csv")}
    exclusions, omissions, deletion_runs, spans = [], [], [], []
    for t in TARGETS:
        pool = [d for d in DONORS if d != t]
        gains = {d: float(by_pair[t, d]["ap50_95_gain_vs_source_pp"]) for d in pool}
        scores = {d: float(by_pair[t, d]["K"]) for d in pool}
        omissions.append(dict(target=t, omitted="none", spearman=rank(pool, gains, scores)))
        for removed in pool:
            omissions.append(dict(target=t, omitted=removed,
                                  spearman=rank([d for d in pool if d != removed], gains, scores)))
        top = min(pool, key=lambda d: (-scores[d], d))
        deletion_values = {d: [] for d in pool}
        for side, domain, role in [("receiver", t, "DESC_B")] + [("donor", d, "ADAPT") for d in pool]:
            for deleted in roles[domain, role]:
                desc = describe([vector[i] for i in roles[domain, role] if i != deleted])
                affected = pool if side == "receiver" else [domain]
                updated = dict(scores)
                for d in affected:
                    a, b = ((descriptors[d, "ADAPT"], desc) if side == "receiver" else
                            (desc, descriptors[t, "DESC_B"]))
                    distance = symmetric_kl(a, b, EPSILON)
                    deletion_values[d].append(distance)
                    updated[d] = compatibility(distance, TAU)
                revised = min(pool, key=lambda d: (-updated[d], d))
                deletion_runs.append(dict(target=t, side=side, domain=domain, removed_parent=deleted,
                                          old_top=top, revised_top=revised, changed=top != revised,
                                          spearman=rank(pool, gains, updated), selected_gain_pp=gains[revised]))
        for donor, values in deletion_values.items():
            old = original[t, donor]
            low, high = min(values), max(values)
            np.testing.assert_allclose([low, high], [float(old[f"{bound}_leave_one_out_D"])
                                                      for bound in ("min", "max")], atol=1e-9, rtol=1e-12)
            spans.append(dict(target=t, donor=donor, D_sym=by_pair[t, donor]["D_sym"], D_min=low,
                              D_max=high, K_min=compatibility(high, TAU), K_max=compatibility(low, TAU),
                              gain_pp=gains[donor]))
    for omitted in sorted({event(t) for t in TARGETS}):
        targets = [t for t in TARGETS if event(t) != omitted]
        values = [r["spearman"] for r in omissions if r["omitted"] == "none" and r["target"] in targets]
        block = [r["spearman"] for r in omissions if r["omitted"] == "none" and r["target"] not in targets]
        exclusions.append(dict(omitted_event=omitted, targets=len(targets), mean_spearman=mean(values),
                               omitted_target_block_spearman=mean(block), omitted_targets=len(block)))
    save_csv(OUT / "secondary_descriptor_deletions.csv", deletion_runs)
    save_csv(OUT / "secondary_descriptor_spans.csv", spans)
    save_csv(OUT / "secondary_donor_omission.csv", omissions)
    save_csv(OUT / "secondary_event_omission.csv", exclusions)
    indicators = [r for r in audited("adaptation_indicators.csv") if int(r["step"]) == 8]
    save_csv(OUT / "secondary_adaptation_indicators.csv", indicators)
    save_json(OUT / "secondary_verification.json", dict(
        payload_hashes_and_orders_verified=len(packet), duration_archive_sha256=digest(AUDIT / "duration_ap.csv"),
        primary_AP_agreement_blocks=144, early_external_prediction_hashes=252,
        verified_spans=len(spans), deletion_decisions=len(deletion_runs),
        deletion_top_donor_changes=sum(r["changed"] for r in deletion_runs)))
    print("Verified secondary archive, all payload orders, and descriptor deletion ranges", flush=True)


if __name__ == "__main__":
    main()
