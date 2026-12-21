"""Secondary donor reranking under the protocol's descriptor sensitivity checks."""
import argparse
from importlib import import_module
from pathlib import Path
import sys

import numpy as np

from inputs import (DONORS, EPSILON, OUT, REPO, TARGETS, digest, metadata, read_csv, read_json,
                    repo_python, save_csv, save_json)

sys.path.insert(0, str(REPO / "scripts"))
from kaho_similarity import describe, symmetric_kl


def encoder():
    """Extract comparison embeddings without running the VisDrone detection head."""
    import torch

    _, parents, _ = metadata()
    legacy = import_module("03_similarity")
    model, checkpoint_version = legacy.load_visdrone()
    layers = model.model[:10].cuda().eval().requires_grad_(False)
    assert all(layer.f == -1 for layer in layers)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    ids = [r["parent_id"] for r in parents if r["split"] in {"ADAPT", "DESC_B"}]
    originals = {r["parent_id"]: r for r in read_csv(REPO / "audit" / "xbd" / "parents.csv")}
    vectors = []
    for parent in ids:
        batch = legacy.tile_input(originals[parent])
        vectors.append(legacy.encode(layers, [batch])[0])
    features = np.asarray(vectors)
    assert features.shape == (128, 896) and np.isfinite(features).all()
    path = OUT / "secondary_visdrone_embeddings.npz"
    np.savez_compressed(path, ids=ids, features=features)
    save_json(OUT / "secondary_visdrone_verification.json", dict(
        descriptor_checkpoint_sha256=digest(Path(legacy.CFG["checkpoint"]).expanduser()),
        embeddings_sha256=digest(path), parents=len(ids), dimension=features.shape[1],
        checkpoint_version=str(checkpoint_version), detector_head_used=False))
    print("Re-extracted 128 comparison backbone embeddings", flush=True)


def oas_parts(samples):
    """OAS shrinkage as an isotropic diagonal plus a low-rank update."""
    x = np.asarray(samples, dtype=np.float64)
    n, d = x.shape
    mean = x.mean(axis=0)
    u = (x - mean) / np.sqrt(n)
    gram = u @ u.T
    mu = np.trace(gram) / d
    alpha = np.square(gram).sum() / (d*d)
    denominator = (n+1)*(alpha - mu**2/d)
    shrinkage = min((alpha + mu**2)/denominator, 1) if denominator > 0 else 1.
    ridge, update = mu*shrinkage, u*np.sqrt(1-shrinkage)
    assert ridge > 0
    kernel = update @ update.T
    middle = np.eye(n) + kernel/ridge
    inverse_trace = d/ridge - np.trace(np.linalg.solve(middle, kernel))/ridge**2
    return mean, ridge, update, middle, inverse_trace


def inverse_apply(parts, value):
    _, ridge, update, middle, _ = parts
    return value/ridge - update.T @ np.linalg.solve(middle, update @ value)/ridge**2


def full_distance(left, right):
    p_mean, p_ridge, p_update, _, p_inverse_trace = left
    q_mean, q_ridge, q_update, _, q_inverse_trace = right
    trace = p_ridge*q_inverse_trace + np.sum(p_update * inverse_apply(right, p_update.T).T)
    trace += q_ridge*p_inverse_trace + np.sum(q_update * inverse_apply(left, q_update.T).T)
    delta = p_mean - q_mean
    quadratic = delta @ (inverse_apply(left, delta) + inverse_apply(right, delta))
    return float(max(0., .25*(trace + quadratic - 2*len(delta))))


def verify_full_distance():
    from sklearn.covariance import oas

    random = np.random.default_rng(12017)
    a, b = random.normal(size=(8, 12)), random.normal(size=(8, 12)) + .3
    sa, sb = oas(a)[0], oas(b)[0]
    ia, ib = np.linalg.inv(sa), np.linalg.inv(sb)
    delta = a.mean(axis=0) - b.mean(axis=0)
    expected = .25*(np.trace(ia @ sb + ib @ sa) - 24 + delta @ (ia + ib) @ delta)
    np.testing.assert_allclose(full_distance(oas_parts(a), oas_parts(b)), expected,
                               atol=1e-12, rtol=1e-12)


def compare():
    from analyze import mean, spearman

    verify_full_distance()
    _, parents, _ = metadata()
    settings = [("primary", slice(None), EPSILON), ("floor_1e-7", slice(None), 1e-7),
                ("floor_1e-5", slice(None), 1e-5), ("layer4_128d", slice(0,128), EPSILON),
                ("layer6_256d", slice(128,384), EPSILON), ("layer9_512d", slice(384,896), EPSILON),
                ("full_covariance_OAS", slice(None), None)]
    with np.load(REPO / "results" / "h1" / "h0.npz") as data:
        frozen = dict(zip(data["ids"].tolist(), data["features"]))
    alternative = OUT / "secondary_visdrone_embeddings.npz"
    extra = {}
    if alternative.exists():
        assert digest(alternative) == read_json(OUT / "secondary_visdrone_verification.json")["embeddings_sha256"]
        with np.load(alternative) as data:
            extra = dict(zip(data["ids"].tolist(), data["features"]))
        assert set(extra) == set(frozen)
        settings += [("visdrone_backbone", slice(None), EPSILON)]
    pool = {(d, r): [p["parent_id"] for p in parents if p["domain"] == d and p["split"] == r]
            for d in DONORS for r in ("ADAPT", "DESC_B")}
    pairs = read_csv(OUT / "compatibility_vs_gain.csv")
    results, detailed = [], []
    for label, subset, floor in settings:
        vectors = extra if label == "visdrone_backbone" else frozen
        statistics = {}
        for key, ids in pool.items():
            samples = np.array([vectors[i][subset] for i in ids])
            statistics[key] = oas_parts(samples) if floor is None else describe(samples)
        for target in TARGETS:
            items = [r for r in pairs if r["target"] == target]
            values = []
            for item in items:
                donor = item["donor"]
                a, b = statistics[donor, "ADAPT"], statistics[target, "DESC_B"]
                d = full_distance(a,b) if floor is None else symmetric_kl(a,b,floor)
                if label == "primary":
                    np.testing.assert_allclose(d, float(item["D_sym"]), atol=1e-9, rtol=1e-12)
                values.append(-d)
                detailed.append(dict(setting=label, target=target, donor=donor, distance=d,
                                     dimension=len(a[0]), variance_floor=floor,
                                     floored_coordinates=None if floor is None
                                     else int((a[1] < floor).sum() + (b[1] < floor).sum())))
            top = min(zip(values, items), key=lambda it: (-it[0], it[1]["donor"]))[1]
            results.append(dict(setting=label, target=target, top_donor=top["donor"],
                                spearman=float(spearman(values, [float(i["ap50_95_gain_vs_source_pp"])
                                                                for i in items]))))
    save_csv(OUT / "secondary_descriptor_specification.csv", detailed)
    save_csv(OUT / "secondary_descriptor_specification_ranks.csv", results)
    save_json(OUT / "secondary_descriptor_specification.json", {
        label: mean([r["spearman"] for r in results if r["setting"] == label])
        for label, _, _ in settings})
    print("Descriptor dimensionality, floor, covariance and encoder diagnostics complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("extract", "compare"))
    if parser.parse_args().phase == "extract":
        repo_python(OUT)
        encoder()
    else:
        compare()
