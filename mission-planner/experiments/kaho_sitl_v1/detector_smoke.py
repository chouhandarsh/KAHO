"""Run the real building checkpoint on satellite development and frozen transfer inputs."""
import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from common import DEFAULT_RUN, digest, read_csv, repo_python, save_csv, save_json
from freeze import validate_lock
from h1 import SMOKE_DONORS, SMOKE_SEED, SMOKE_TARGET


def image_batch(rows):
    import torch

    images, labels = [], []
    for row in rows:
        with np.load(row["file"], allow_pickle=False) as tile:
            rgb, truth = tile["image"], tile["truth"]
        rgb_hash = row.get("rgb", row.get("rgb_sha256"))
        if rgb_hash and hashlib.sha256(rgb.tobytes()).hexdigest() != rgb_hash:
            raise ValueError(f"Changed RGB: {row['file']}")
        images.append(rgb)
        labels.append(truth)
    data = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().cuda()
    return data, labels


def matches(a, b):
    if len(a) != len(b):
        raise ValueError("Prediction sets differ in frame count")
    shape_mismatches = sum(x.shape != y.shape for x, y in zip(a, b))
    coordinate_error = max((float(np.max(np.abs(x[:, :4]-y[:, :4])))
                            for x, y in zip(a, b) if x.shape == y.shape and len(x)), default=0.)
    score_error = max((float(np.max(np.abs(x[:, 4]-y[:, 4])))
                       for x, y in zip(a, b) if x.shape == y.shape and len(x)), default=0.)
    return dict(exact_frames=sum(np.array_equal(x,y) for x,y in zip(a,b)), frames=len(a),
                shape_mismatches=shape_mismatches, max_equal_shape_box_difference_px=coordinate_error,
                max_equal_shape_score_difference=score_error)


def archived(target, donor, seed):
    with np.load(f"results/h1_test/predictions/{target}__{donor}_{seed}.npz", allow_pickle=False) as f:
        return np.split(f["boxes"], np.cumsum(f["counts"])[:-1])


def overlay(rgb, boxes, truth, path, confidence=.25):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    for _, x, y, w, h in truth:
        draw.rectangle(((x-w/2)*512,(y-h/2)*512,(x+w/2)*512,(y+h/2)*512),
                       outline="#56D6FF", width=1)
    for x1, y1, x2, y2, score, _ in boxes:
        if score >= confidence:
            draw.rectangle((x1, y1, x2, y2), outline="#FFB63C", width=2)
            draw.text((x1, y1), f"{score:.2f}", fill="#FFF3BE")
    image.save(path)


def main(run):
    validate_lock(run)
    repo_python(run)
    import torch
    from kaho_source import coco_metrics, predict
    from kaho_tta import System, check_state, decode_payload, restore

    folder = run / "detector_smoke"
    folder.mkdir(exist_ok=True)
    source = System().requires_grad_(False)
    receiver = System().requires_grad_(False)
    donor = System().requires_grad_(False)
    if source.base.names != {0: "building"} or any(p.requires_grad for p in source.base.parameters()):
        raise ValueError("Unexpected building detector or unfrozen base")
    check_state(source.state_dict(), receiver.state_dict(), exact=True)
    check_state(source.state_dict(), donor.state_dict(), exact=True)

    dev = [r for r in read_csv("results/h1_validation/tiles.csv") if r["target"] == "midwest-flooding"]
    x, y = image_batch(dev)
    prediction = predict(source, x)
    measure = coco_metrics(y, prediction)
    if not measure["detections"]:
        measure["precision"] = None
    sample = next((i for i, (t, p) in enumerate(zip(y, prediction)) if len(t) and np.any(p[:, 4] >= .25)),
                  next(i for i, t in enumerate(y) if len(t)))
    rgb = x[sample].permute(1,2,0).cpu().numpy()
    Image.fromarray(rgb).save(folder / "dev_satellite_rgb.png")
    overlay(rgb, prediction[sample], y[sample], folder / "dev_satellite_overlay.png")
    max_scale = {k: list(v.shape[1:]) for k,v in source.features.items()}
    frozen_detection = dict(
        imagery="xBD satellite development, no flight pose", domain="midwest-flooding",
        frames=len(x), annotations=sum(map(len,y)), sample_source=dev[sample]["file"],
        sample_annotation_count=len(y[sample]), sample_detections_at_025=int((prediction[sample][:,4]>=.25).sum()),
        classes=source.base.names, input_size=[512,512], feature_scales=max_scale, preprocessing="native RGB / 255",
        base_entries=len(source.base.state_dict()), adapter_parameters=sum(p.numel() for p in source.adapters.parameters()),
        hardware=torch.cuda.get_device_name(), gpu_peak_bytes=torch.cuda.max_memory_allocated(),
        torch=str(torch.__version__), **measure,
    )
    save_json(folder / "development.json", frozen_detection)
    print("Development detector:", frozen_detection, flush=True)
    del x, y

    selected = [r for r in read_csv("results/h1_test/tiles.csv") if r["target"] == SMOKE_TARGET]
    x, labels = image_batch(selected)
    inventory = {r["domain"]: r for r in read_csv("results/h1/checkpoints.csv")
                 if (int(r["step"]),int(r["seed"])) == (8,SMOKE_SEED)}
    payloads = {}
    for name in (SMOKE_TARGET, *SMOKE_DONORS):
        row = inventory[name]
        if digest(row["payload"]) != row["sha256"]:
            raise ValueError("Changed donor")
        payloads[name] = decode_payload(Path(row["payload"]).read_bytes())
    fresh_adapter = {k:v.detach().clone() for k,v in receiver.adapters.state_dict().items()}
    comparisons = []
    for state in ("fresh", "adapted"):
        own_model = "source" if state == "fresh" else SMOKE_TARGET
        own_seed = 0 if state == "fresh" else SMOKE_SEED
        own_adapter = fresh_adapter if state == "fresh" else payloads[SMOKE_TARGET]["adapters"]
        receiver.adapters.load_state_dict(own_adapter, strict=True)
        baseline = predict(receiver, x)
        ref = matches(baseline, archived(SMOKE_TARGET, own_model, own_seed))
        for d in SMOKE_DONORS:
            receiver.adapters.load_state_dict(own_adapter, strict=True)
            check_state(receiver.adapters.state_dict(), own_adapter, exact=True)
            restore(donor, payloads[d])
            torch.cuda.synchronize()
            start = perf_counter()
            restore(receiver, payloads[d])
            torch.cuda.synchronize()
            load_ms = (perf_counter()-start)*1000
            donor_boxes, receiver_boxes = predict(donor, x), predict(receiver, x)
            match = matches(donor_boxes, receiver_boxes)
            reproduction = matches(receiver_boxes, archived(SMOKE_TARGET, d, SMOKE_SEED))
            check_state(source.base.state_dict(), receiver.base.state_dict(), exact=True)
            comparisons.append(dict(receiver=state, donor=d, **match, load_ms=load_ms,
                                    archive_exact_frames=reproduction["exact_frames"],
                                    own_archive_exact_frames=ref["exact_frames"],
                                    archive_max_box_difference_px=reproduction["max_equal_shape_box_difference_px"],
                                    archive_max_score_difference=reproduction["max_equal_shape_score_difference"]))
            np.savez_compressed(folder / f"{state}__{d}.npz", boxes=np.concatenate(receiver_boxes),
                                counts=np.asarray(list(map(len,receiver_boxes))))
            print(state, d, match["exact_frames"], "/", match["frames"], flush=True)
    save_csv(folder / "restore_checks.csv", comparisons)
    if any(r["exact_frames"] != r["frames"] for r in comparisons):
        raise ValueError("Donor and restored receiver predictions differ; see restore_checks.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    main(parser.parse_args().run.resolve())
