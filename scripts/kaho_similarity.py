"""Statistics in KAHO K7, 22, 26a and 27. All sums use float64."""
import numpy as np


def describe(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Need at least two finite feature vectors of equal positive dimension")
    return x.mean(axis=0), x.var(axis=0, ddof=0)


def symmetric_kl(p, q, eps):
    mu, var, nu, other = [np.asarray(a, dtype=np.float64) for a in (*p, *q)]
    if not (mu.ndim == 1 and mu.size and mu.shape == var.shape == nu.shape == other.shape):
        raise ValueError("Descriptor shape mismatch")
    if not np.isfinite([mu, var, nu, other]).all() or not np.isfinite(eps) or eps <= 0:
        raise ValueError("Invalid Gaussian parameters or floor")
    if np.any(var < 0) or np.any(other < 0):
        raise ValueError("Variance cannot be negative")
    v = np.maximum(var, eps)
    w = np.maximum(other, eps)
    return float(0.25 * np.sum(v / w + w / v - 2 + (mu - nu)**2 * (1 / v + 1 / w)))


def compatibility(distance, tau):
    if not np.isfinite(tau) or tau <= 0 or not np.isfinite(distance) or distance < 0:
        raise ValueError("Invalid temperature or distance")
    return float(np.exp(-distance / tau))


def overlaps(a, b):
    # Positive intersection of the union envelopes of the supplied pre/post bounds.
    return (min(a["east"], b["east"]) > max(a["west"], b["west"]) and
            min(a["north"], b["north"]) > max(a["south"], b["south"]))


def check_partition(rows):
    """Refuse duplicates, pre/post reuse, or overlapping locations across roles."""
    ids, files, pixels = set(), set(), {}
    for i, r in enumerate(rows):
        if r["parent_id"] in ids:
            raise ValueError("Duplicate parent " + r["parent_id"])
        ids.add(r["parent_id"])
        if not (r["west"] < r["east"] and r["south"] < r["north"]):
            raise ValueError("Invalid bounds")
        for phase in ("pre", "post"):
            path, digest = r[phase+"_image"], r[phase+"_rgb_sha256"]
            if path in files:
                raise ValueError("Duplicate file " + path)
            files.add(path)
            if digest in pixels and pixels[digest] != r["role"]:
                raise ValueError("Duplicate RGB pixels across roles " + path)
            pixels[digest] = r["role"]
        for earlier in rows[:i]:
            if earlier["role"] != r["role"] and overlaps(earlier, r):
                raise ValueError(f"Cross-role overlap {earlier['parent_id']} / {r['parent_id']}")


def components(rows):
    parent = list(range(len(rows)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = 0
    for i, row in enumerate(rows):
        for j, other in enumerate(rows[:i]):
            if overlaps(row, other):
                parent[find(i)] = find(j)
                edges += 1
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(find(i), []).append(row)
    return list(groups.values()), edges


def partition(rows, cfg):
    """Keep overlapping locations together, then select by metadata alone."""
    rng = np.random.default_rng(cfg["partition_seed"])
    sets = {}
    details = {}
    for label in ("source", "target"):
        eligible = [r for r in rows if r["event"] == cfg[label+"_event"] and
                    r["post_catalog"] == cfg[label+"_catalog"]]
        groups, edges = components(eligible)
        sets[label] = groups
        details[label] = dict(n=len(eligible), components=len(groups), overlaps=edges)
        for group in groups:
            for r in group:
                r["component"] = min(x["parent_id"] for x in group)
                r["role"] = "SOURCE_UNUSED" if label == "source" else "FLORENCE_RESERVED"
    # Uniformly permute whole components. Condition on exact boundaries only.
    g = sets["source"]
    size, n = cfg["source_group_n"], cfg["descriptor_n"]
    for _ in range(10000):
        order = rng.permutation(len(g))
        ends = np.cumsum([len(g[i]) for i in order])
        if size in ends and 2*size in ends:
            break
    else:
        raise ValueError("Cannot form two groups without cutting overlaps")
    for i, end in zip(order, ends):
        if end <= 2*size:
            for r in g[i]:
                r["role"] = "CA_A" if end <= size else "CA_B"
    # A target singleton has no overlapping parent in this acquisition.
    singletons = [group[0] for group in sets["target"] if len(group) == 1]
    if len(singletons) < n:
        raise ValueError("Too few nonoverlapping target parents")
    for i in rng.choice(len(singletons), n, replace=False):
        singletons[i]["role"] = "DESC_B"
    # Three equal-size source panels without reusing any location component.
    for role in ("CA_A", "CA_B"):
        pool = [group for group in g if group[0]["role"] == role]
        if len(pool) < n * len(cfg["panel_seeds"]):
            raise ValueError("Too few source components for independent panels")
        for seed in cfg["panel_seeds"]:
            local = np.random.default_rng([seed, int(role == "CA_B")])
            for idx in sorted(local.choice(len(pool), n, replace=False), reverse=True):
                block = pool.pop(idx)
                block[local.integers(len(block))]["panel"] = seed
    for r in rows:
        r.setdefault("role", "OTHER_RESERVED")
        r.setdefault("component", "")
        r.setdefault("panel", "")
    check_partition(rows)
    return details
