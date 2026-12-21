"""Measure frozen predictions and resample paired spatial groups and orders."""
import os

import numpy as np
from numba import njit, prange, set_num_threads

from inputs import (ARCHIVE, ARMS, CONF, OUT, REPO, SEEDS, TARGETS, digest, metadata, name,
                    read_csv, save_csv, save_json)
from verify_fast_coco import IOU, RECALL, coco_ap100, tile_matches


def match_arrays(labels, predictions, max_detections=100):
    scores, hits, tiles = [], [], []
    for tile, (truth, pred) in enumerate(zip(labels, predictions, strict=True)):
        assert len(pred) <= max_detections and np.isfinite(pred).all() and np.isfinite(truth).all()
        assert np.all(truth[:, 0] == 0) and np.all(pred[:, 5] == 0)
        x, y, w, h = truth.astype(np.float64)[:, 1:].T
        left, top = (x - w / 2) * 512, (y - h / 2) * 512
        ground = np.column_stack([left, top, left + w * 512, top + h * 512])
        pred = pred[np.argsort(-pred[:, 4], kind="stable")].astype(np.float64)
        scores.append(pred[:, 4])
        hits.append(tile_matches(ground, pred, IOU))
        tiles.extend([tile] * len(pred))
    confidence = np.concatenate(scores)
    order = np.argsort(-confidence, kind="stable")
    return confidence[order], np.asarray(tiles)[order], np.concatenate(hits, axis=1)[:, order]


def score_cache(confidence, tiles, hits):
    boundary = np.flatnonzero(np.r_[
        True, (np.diff(confidence) != 0) | (np.diff(tiles) != 0), True])
    blocks = np.repeat(np.arange(len(boundary) - 1), np.diff(boundary))
    hit_indices = [np.flatnonzero(row) for row in hits]
    indices = np.concatenate(hit_indices)
    offsets = np.r_[0, np.cumsum(list(map(len, hit_indices)))]
    return tiles[boundary[:-1]], boundary, blocks, indices, offsets


@njit(parallel=True)
def ap_draws(tile_weights, truth_counts, block_tiles, boundary, blocks, indices, offsets):
    # The stable COCO sort traverses copies of an image in order within a
    # confidence tie. Each tie block occupies its exact replicated rank range.
    result = np.zeros((len(tile_weights), len(IOU)))
    for draw in prange(len(tile_weights)):
        weights = tile_weights[draw]
        n = truth_counts[draw]
        totals = np.zeros(len(boundary), dtype=np.int64)
        for i in range(len(block_tiles)):
            totals[i+1] = totals[i] + weights[block_tiles[i]] * (boundary[i+1] - boundary[i])
        positions = np.empty(totals[-1], dtype=np.int64)
        for iou in range(len(IOU)):
            count = 0
            start = offsets[iou]
            end = offsets[iou + 1]
            while start < end:
                block = blocks[indices[start]]
                stop = start + 1
                while stop < end and blocks[indices[stop]] == block:
                    stop += 1
                width = boundary[block+1] - boundary[block]
                rank = totals[block] + 1 - boundary[block]
                for copy in range(weights[block_tiles[block]]):
                    for k in range(start, stop):
                        positions[count] = rank + copy * width + indices[k]
                        count += 1
                start = stop
            level = np.searchsorted(RECALL, count / n, side="right") - 1
            best, accumulated = 0.0, 0.0
            for k in range(count, 0, -1):
                best = max(best, k / (positions[k-1] + np.spacing(1.0)))
                recall_before = (k - 1) / n
                while level >= 0 and RECALL[level] > recall_before:
                    accumulated += best
                    level -= 1
            result[draw, iou] = (accumulated + best) / len(RECALL)
    return result


def main():
    from hashlib import sha256

    set_num_threads(min(8, os.cpu_count() or 1))
    _, _, rows = metadata()
    score_hash = digest(OUT / "frozen_scores.csv")
    saved = {(r["target"], r["model"], int(r["seed"])): r
             for r in read_csv(ARCHIVE / "inference.csv")}
    audit = OUT / "matches"
    audit.mkdir(exist_ok=True)
    rng = np.random.default_rng(CONF["bootstrap_seed"])
    draws = CONF["draws"]
    orders = rng.integers(len(SEEDS), size=(draws, len(SEEDS)))
    all_points, group_counts, verification, density = [], {}, [], []
    for target in TARGETS:
        rows_t = [r for r in rows if r["target"] == target]
        groups, tile_group = np.unique([r["group"] for r in rows_t], return_inverse=True)
        group_counts[target] = len(groups)
        labels = []
        for row in rows_t:
            with np.load(REPO / row["file"]) as stored:
                truth = stored["truth"]
            assert sha256(truth.tobytes()).hexdigest() == row["labels_sha"]
            assert len(truth) == int(row["boxes"])
            labels.append(truth)
        counts = np.array(list(map(len, labels)))
        gt = counts.sum()
        density.append(dict(target=target, tiles=len(rows_t), labels=int(gt),
                            crowded_tiles=int((counts > 100).sum()),
                            boxes_beyond_cap=int(np.maximum(0, counts - 100).sum()),
                            hard_recall_ceiling=float(np.minimum(100, counts).sum() / gt)))
        sampled = rng.integers(len(groups), size=(draws, len(groups)))
        group_weights = np.array([np.bincount(g, minlength=len(groups)) for g in sampled])
        weights = np.vstack([np.ones(len(labels), dtype=np.int64), group_weights[:, tile_group]])
        truth_counts = weights @ counts
        assert np.all(truth_counts > 0)
        ap = []
        for model, seed in ARMS:
            key = target, model, seed
            row = saved[key]
            path = ARCHIVE / "predictions" / name(*key)
            assert digest(path) == row["sha256"]
            with np.load(path) as data:
                pred = np.split(data["boxes"], np.cumsum(data["counts"])[:-1])
            confidence, tile, hits = match_arrays(labels, pred)
            np.savez_compressed(audit / name(*key), tile=tile, scores=confidence,
                                matched=np.packbits(hits, axis=1), iou=IOU)
            block = ap_draws(weights, truth_counts, *score_cache(confidence, tile, hits))
            expected = coco_ap100(labels, pred)
            np.testing.assert_allclose([block[0, 0], block[0].mean()],
                                       [expected["map50"], expected["map50_95"]], atol=1e-12, rtol=0)
            if model in ("source", target) and seed in (0, SEEDS[0]):
                for j in (1, 2):
                    ids = np.repeat(np.arange(len(labels)), weights[j])
                    exact = coco_ap100([labels[i] for i in ids], [pred[i] for i in ids])
                    np.testing.assert_allclose([block[j, 0], block[j].mean()],
                                               [exact["map50"], exact["map50_95"]], atol=1e-12, rtol=0)
                    verification.append(dict(target=target, model=model, order=seed, draw=j,
                                             expanded_tiles=len(ids), matched=True))
            ap.append(np.column_stack([block[:, 0], block.mean(axis=1)]))
            passed = confidence >= .25
            tp, total = int(hits[0, passed].sum()), int(passed.sum())
            assert tp == expected["tp"] and total == expected["detections"]
            all_points.append(dict(
                target=target, model=model, order=seed, ap50=expected["map50"],
                ap50_95=expected["map50_95"], precision=tp/total if total else None,
                recall=tp/int(gt), tp=tp, fp=total-tp, fn=int(gt)-tp, labels=int(gt),
                pre_threshold_predictions=len(confidence), prediction_sha256=row["sha256"]))
        np.savez_compressed(OUT / f"bootstrap_{target}.npz", ap=np.array(ap),
                            order_indices=orders, group_weights=group_weights, group_names=groups)
        save_csv(OUT / "all_evaluations.csv", all_points)
        print(target, f"{len(groups)} groups, {draws} AP-recomputed draws", flush=True)
    save_csv(OUT / "detection_cap.csv", density)
    assert digest(OUT / "frozen_scores.csv") == score_hash
    save_json(OUT / "measurement_verification.json", dict(
        draws=draws, seed=CONF["bootstrap_seed"], geographic_groups=group_counts,
        exact_unit_weight_score_checks=len(all_points), duplicate_tile_reference_checks=verification,
        thresholds=IOU.tolist(), label_sha_checks=len(rows), frozen_scores_sha256=score_hash))


if __name__ == "__main__":
    main()
