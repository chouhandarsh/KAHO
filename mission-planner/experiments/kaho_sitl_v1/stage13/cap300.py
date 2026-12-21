"""Secondary AP300 diagnostic using the same checkpoint and NMS settings."""
import argparse
import gc
from hashlib import sha256
import os
import sys

import numpy as np

from inputs import (ARCHIVE, ARMS, OUT, REPO, TARGETS, digest, metadata, name,
                    read_csv, repo_python, save_csv, save_json)


CAP = 300
FOLDER = OUT / "secondary_ap300"


def predict300():
    import torch
    import torchvision

    dependency_path = os.environ.get("KAHO_YOLO_PACKAGES")
    if dependency_path:
        sys.path.append(dependency_path)
    from kaho_source import cfg, predict
    from kaho_tta import System, check_state, decode_payload, restore

    _, _, tiles = metadata()
    payloads = {(r["donor"], int(r["seed"])): decode_payload((REPO / r["package"]).read_bytes())
                for r in read_csv(OUT / "payloads.csv") if digest(REPO / r["package"]) == r["sha256"]}
    assert len(payloads) == 24
    expected = {(r["target"], r["model"], int(r["seed"])): r
                for r in read_csv(ARCHIVE / "inference.csv")}
    source = System().requires_grad_(False)
    assert source.base.names == {0: "building"} and cfg["max_det"] == 100
    src_state, src_adapters = source.base.state_dict(), source.adapters.state_dict()
    index = FOLDER / "index.csv"
    prior = {(r["target"], r["model"], int(r["order"])): r for r in read_csv(index)} if index.exists() else {}
    logs = []
    for t in TARGETS:
        rows = [r for r in tiles if r["target"] == t]
        images = torch.empty((len(rows), 3, 512, 512), dtype=torch.uint8, device="cuda")
        for j, row in enumerate(rows):
            with np.load(REPO / row["file"]) as data:
                rgb = data["image"]
            assert sha256(rgb.tobytes()).hexdigest() == row["rgb"]
            images[j].copy_(torch.from_numpy(rgb).permute(2, 0, 1))
        for d, s in ARMS:
            key = t, d, s
            path = FOLDER / name(*key)
            if key in prior:
                assert prior[key]["sha256"] == digest(path)
                logs.append(prior[key])
                continue
            net = System().requires_grad_(False)
            check_state(src_state, net.base.state_dict(), exact=True)
            if s:
                restore(net, payloads[d, s])
            try:
                cfg["max_det"] = CAP
                preds = predict(net, images)
            finally:
                cfg["max_det"] = 100
            check_state(src_state, net.base.state_dict(), exact=True)
            check_state(payloads[d, s]["adapters"] if s else src_adapters, net.adapters.state_dict(), exact=True)
            archived = ARCHIVE / "predictions" / name(*key)
            assert digest(archived) == expected[key]["sha256"]
            with np.load(archived) as data:
                original = np.split(data["boxes"], np.cumsum(data["counts"])[:-1])
            for pred, ref in zip(preds, original, strict=True):
                assert len(pred) <= CAP
                np.testing.assert_array_equal(pred[:100], ref)
            boxes = np.concatenate(preds)
            np.savez(path, boxes=boxes, counts=np.array(list(map(len, preds))))
            logs.append(dict(target=t, model=d, order=s, sha256=digest(path), detections=len(boxes),
                             inference_cap=CAP, ap100_prediction_prefix_exact=True))
            save_csv(index, logs)
            del net
            gc.collect()
        print(t, len(logs), "AP300 blocks", flush=True)


def score300():
    from analyze import mean, spearman
    from measure import ap_draws, match_arrays, score_cache

    _, _, tiles = metadata()
    index = read_csv(FOLDER / "index.csv")
    assert len(index) == 150
    base = {(r["target"], r["model"], int(r["order"])): float(r["ap50_95"])
            for r in read_csv(OUT / "all_evaluations.csv")}
    rows = []
    for t in TARGETS:
        labels = []
        for item in (r for r in tiles if r["target"] == t):
            with np.load(REPO / item["file"]) as data:
                truth = data["truth"]
            assert sha256(truth.tobytes()).hexdigest() == item["labels_sha"]
            labels.append(truth)
        gt = np.array([sum(map(len, labels))])
        weight = np.ones((1, len(labels)), dtype=np.int64)
        for r in (a for a in index if a["target"] == t):
            key = t, r["model"], int(r["order"])
            path = FOLDER / name(*key)
            assert digest(path) == r["sha256"] and int(r["inference_cap"]) == CAP
            with np.load(path) as data:
                predictions = np.split(data["boxes"], np.cumsum(data["counts"])[:-1])
            conf, tile, hits = match_arrays(labels, predictions, max_detections=CAP)
            ap = ap_draws(weight, gt, *score_cache(conf, tile, hits))[0]
            mask = conf >= .25
            tp, detected = int(hits[0, mask].sum()), int(mask.sum())
            rows.append(dict(target=t, model=key[1], order=key[2], ap50=ap[0], ap50_95=ap.mean(),
                             ap50_95_at_100=base[key], precision=tp/detected if detected else None,
                             recall=tp/gt[0], tp=tp, fp=detected-tp, fn=gt[0]-tp,
                             inference_cap=CAP, evaluation_cap=CAP))
    save_csv(FOLDER / "evaluations.csv", rows)
    scores = {(r["target"], r["model"], r["order"]): r["ap50_95"] for r in rows}
    pairs, by_target = read_csv(OUT / "compatibility_vs_gain.csv"), []
    for t in TARGETS:
        pool = [p for p in pairs if p["target"] == t]
        src, src_100 = scores[t, "source", 0], base[t, "source", 0]
        r = {"target": t, "source_AP100": src_100, "source_AP300": src}
        for p in pool:
            d = p["donor"]
            p["gain_300_vs_source_pp"] = 100*(mean([scores[t, d, s] for m, s in ARMS if m == d]) - src)
        r["spearman_ap100"] = float(spearman([float(p["K"]) for p in pool],
                                            [float(p["ap50_95_gain_vs_source_pp"]) for p in pool]))
        r["spearman_ap300"] = float(spearman([float(p["K"]) for p in pool],
                                            [p["gain_300_vs_source_pp"] for p in pool]))
        by_target.append(r)
    save_csv(FOLDER / "pair_comparison.csv", pairs)
    save_csv(FOLDER / "ranking_comparison.csv", by_target)
    save_json(FOLDER / "summary.json", dict(
        inference_cap=CAP, evaluation_cap=CAP, ap100_prefix_checks=len(index),
        equal_target_spearman_ap100=mean([r["spearman_ap100"] for r in by_target]),
        equal_target_spearman_ap300=mean([r["spearman_ap300"] for r in by_target]),
        by_target=by_target))
    print("AP300 secondary ranking complete", flush=True)


def reference300():
    import contextlib
    import io

    import kaho_source as legacy

    class Coco300(legacy.COCOeval):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.params.maxDets = [1, 10, CAP]

        def summarize(self):
            vals = self.eval["precision"][:, :, 0, 0, 2]
            self.stats = [vals[vals >= 0].mean(), vals[0, vals[0] >= 0].mean()]

    original = legacy.COCOeval
    _, _, tiles = metadata()
    scored = {r["target"]: r for r in read_csv(FOLDER / "evaluations.csv") if r["model"] == "source"}
    checked = []
    try:
        legacy.COCOeval = Coco300
        for t in TARGETS:
            labels = []
            for row in (r for r in tiles if r["target"] == t):
                with np.load(REPO / row["file"]) as data:
                    truth = data["truth"]
                assert sha256(truth.tobytes()).hexdigest() == row["labels_sha"]
                labels.append(truth)
            with np.load(FOLDER / name(t, "source", 0)) as data:
                predictions = np.split(data["boxes"], np.cumsum(data["counts"])[:-1])
            with contextlib.redirect_stdout(io.StringIO()):
                expected = legacy.coco_metrics(labels, predictions)
            np.testing.assert_allclose([expected["map50"], expected["map50_95"]],
                                       [float(scored[t]["ap50"]), float(scored[t]["ap50_95"])],
                                       atol=1e-12, rtol=0)
            checked.append(t)
    finally:
        legacy.COCOeval = original
    save_json(FOLDER / "reference_verification.json", dict(
        source_blocks=checked, independent_evaluator="pycocotools.COCOeval", max_dets=CAP))
    print("Direct COCOeval verified all six AP300 source blocks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "score", "reference"))
    args = parser.parse_args()
    if args.phase == "predict":
        FOLDER.mkdir(exist_ok=True)
        repo_python(OUT)
        predict300()
    elif args.phase == "score":
        from numba import set_num_threads

        set_num_threads(min(8, os.cpu_count() or 1))
        score300()
    else:
        repo_python(OUT)
        reference300()
