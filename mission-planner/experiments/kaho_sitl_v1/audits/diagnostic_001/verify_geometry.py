"""Independently reproduce KL, scores, archived AP arithmetic and descriptor sensitivity."""
from collections import defaultdict
import math

import numpy as np

from audit_common import BASE, OUT, REPO, RUN, SEEDS, protect, read_csv, read_json, repo_python, save_csv, save_json


def describe(vectors):
    x = np.asarray(vectors, dtype=np.float64)
    return x.mean(axis=0), x.var(axis=0, ddof=0)


def components(a, b, eps):
    mu, raw = a
    nu, other = b
    v, w = np.maximum(raw,eps), np.maximum(other,eps)
    gap = (mu-nu)**2
    variance = .25 * (v-w)**2 / (v*w)
    mean = .25 * gap * (1/v+1/w)
    directed_ab = .5*np.sum(np.log(w/v)+(v+gap)/w-1)
    directed_ba = .5*np.sum(np.log(v/w)+(w+gap)/v-1)
    terms = variance+mean
    d = float(terms.sum())
    if not np.isclose(d, .5*(directed_ab+directed_ba), rtol=1e-12, atol=1e-12):
        raise ValueError("Independent directional KL sums do not match")
    return d, variance, mean, int((raw<eps).sum()), int((other<eps).sum())


def compare_ap():
    archived = read_csv(BASE/"evaluations.csv")
    catalog = {(r["target"],r["model"],int(r["seed"])):r for r in archived}
    rows = read_csv(BASE/"donor_matrix.csv")
    for row in rows:
        target,seed = row["target"],int(row["seed"])
        own = catalog[target, "source", 0] if row["receiver"]=="fresh" else catalog[target,target,seed]
        donor = catalog[target,row["donor"],seed]
        delta = 100*(float(donor["map50_95"])-float(own["map50_95"]))
        if (delta != float(row["DeltaAP_pp"]) or row["AP_own"] != own["map50_95"]
                or row["AP_after"] != donor["map50_95"]
                or donor["prediction_file"] != row["donor_prediction_file"]
                or own["prediction_file"] != row["own_prediction_file"]
                or (row["eval_tiles"],row["eval_boxes"]) != (donor["frames"],donor["annotations"])
                or (own["frames"],own["annotations"]) != (donor["frames"],donor["annotations"])):
            raise ValueError("AP, evaluation block or adapter identity mismatch")
    return rows


def main():
    protect()
    repo_python(OUT)
    from kaho_similarity import symmetric_kl,compatibility

    cfg = read_json("configs/11_h1.yaml")
    eps,tau = cfg["epsilon"],cfg["diagnostic_tau"]
    random = np.random.default_rng(20261219)
    cases = [((np.array([0.]),np.array([0.])),(np.array([1.]),np.array([1.]))) ]
    for width in (1,17,896):
        for _ in range(20):
            cases.append(tuple((random.normal(size=width),np.exp(random.uniform(-18,5,size=width))) for _ in range(2)))
    for a,b in cases:
        expected = components(a,b,eps)[0]
        np.testing.assert_allclose([symmetric_kl(a,b,eps),symmetric_kl(b,a,eps)],expected,rtol=1e-12,atol=1e-12)
        assert symmetric_kl(a,a,eps) == 0
    # Feature whitening is not required to preserve the dimensionless ratio when no floor is hit.
    a = (np.array([.2,.3]),np.array([.1,.2]))
    b = (np.array([.1,.2]),np.array([.2,.01]))
    factor = np.array([9.,.5])
    np.testing.assert_allclose(components(a,b,eps)[0],components(
        (a[0]*factor,a[1]*factor**2),(b[0]*factor,b[1]*factor**2),eps)[0],rtol=1e-14)
    rows = compare_ap()
    parents = read_csv("results/h1/locked_parents.csv")
    source = np.load(OUT/"source_vectors.npy",allow_pickle=False)
    if source.shape != (254,896):
        raise ValueError("Wrong source feature ledger")
    with np.load("results/h1/h0.npz", allow_pickle=False) as data:
        cache = dict(zip(data["ids"].tolist(),data["features"]))
    domains = sorted({r["domain"] for r in parents})
    targets = sorted({r["target"] for r in rows})
    target_raw = {name: np.stack([cache[r["parent_id"]] for r in parents
                                 if (r["domain"],r["split"])==(name,"DESC_B")]) for name in domains}
    target_stats = {name: describe(value) for name,value in target_raw.items()}
    packages = read_csv("results/h1/checkpoints.csv")
    raw = {(r["domain"],int(r["seed"]),int(r["step"])):
           np.stack([cache[pid] for pid in r["contributors"].split("|")]) for r in packages}
    donor = {key:describe(value) for key,value in raw.items()}
    original = {(r["target"],r["donor"],int(r["seed"])):r for r in read_csv("results/h1/compatibility.csv")}
    detailed, scores = [], {}
    errors = []
    old = {(r["target"],r["candidate"],int(r["seed"])):r for r in read_csv(BASE/"compatibility_before_scoring.csv")}
    source_stats = describe(source)
    for target,v in target_stats.items():
        fresh_d = components(v,source_stats,eps)[0]
        scores[target,"source",0,0] = fresh_d,math.exp(-fresh_d/tau)
        for (who,seed,step),u in donor.items():
            d,a,b,ft,fd = components(v,u,eps)
            score = math.exp(-d/tau)
            scores[target,who,seed,step] = d,score
            terms = a+b
            ordered = np.sort(terms)
            detailed.append(dict(target=target, donor=who, seed=seed, step=step, K=score,D=d,
                                 mean_share=float(b.sum()/d) if d else 0., variance_share=float(a.sum()/d) if d else 0.,
                                 floor_target=ft,floor_donor=fd,top_channel_share=float(ordered[-1]/d) if d else 0.,
                                 top_9_channels_share=float(ordered[-9:].sum()/d) if d else 0.,
                                 stride8_share=float(terms[:128].sum()/d) if d else 0.,
                                 stride16_share=float(terms[128:384].sum()/d) if d else 0.,
                                 stride32_share=float(terms[384:].sum()/d) if d else 0.))
            computed = symmetric_kl(v,u,eps)
            np.testing.assert_allclose(computed,d,rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(compatibility(computed,tau),score,rtol=1e-12,atol=1e-15)
            if step==8:
                reference=original[target,who,seed]
                np.testing.assert_allclose([d,score],[float(reference["D"]),float(reference["K"])],rtol=1e-12,atol=1e-15)
                errors.append(abs(d-float(reference["D"])))
    for key,row in old.items():
        t,d,s=key
        np.testing.assert_allclose(scores[t,d,s,8 if s else 0],
                                   [float(row["D_sym"]),float(row["K"])],rtol=1e-12,atol=1e-15)
    for row in rows:
        t,d,s = row["target"],row["donor"],int(row["seed"])
        od,ok= scores[t,"source",0,0] if row["receiver"]=="fresh" else scores[t,t,s,8]
        dd,k= scores[t,d,s,8]
        np.testing.assert_allclose([od,ok,dd,k,k-ok],
                                   [float(row[e]) for e in ("D_own","K_own","D_sym","K_Bk","DeltaK")],
                                   rtol=1e-11,atol=1e-15)
    save_csv(OUT/"distance_components.csv",detailed)

    # Single-parent deletions perturb the evidence set, not the KAHO equation or threshold.
    jackknife = []
    def winner(values):
        return min(values,key=lambda x:(-values[x],x))
    for target in targets:
        pool = {name: scores[target,name,1729,8][1] for name in domains if name!=target}
        original_winner = winner(pool)
        for i in range(8):
            alt = describe(np.delete(target_raw[target],i,axis=0))
            revised = {name:math.exp(-components(alt,donor[name,1729,8],eps)[0]/tau) for name in pool}
            jackknife.append(dict(target=target,side="target",deleted_index=i,donor="",original_top=original_winner,
                                  revised_top=winner(revised),changed=winner(revised)!=original_winner))
        for name in pool:
            for i in range(8):
                alt = describe(np.delete(raw[name,1729,8],i,axis=0))
                revised = dict(pool,**{name:math.exp(-components(target_stats[target],alt,eps)[0]/tau)})
                jackknife.append(dict(target=target,side="donor",deleted_index=i,donor=name,original_top=original_winner,
                                      revised_top=winner(revised),changed=winner(revised)!=original_winner))
    save_csv(OUT/"descriptor_leave_one_image.csv",jackknife)
    measured = [r for r in detailed if r["target"] in targets and r["donor"]!=r["target"]]
    def stats_for(step):
        selection=[r for r in measured if r["step"]==step]
        return dict(n=len(selection), floor_pairs=sum(r["floor_donor"]+r["floor_target"]>0 for r in selection),
                    mean_share_median=float(np.median([r["mean_share"] for r in selection])),
                    top_9_channels_share_median=float(np.median([r["top_9_channels_share"] for r in selection])),
                    top_channel_share_max=max(r["top_channel_share"] for r in selection),
                    stride8_share_median=float(np.median([r["stride8_share"] for r in selection])),
                    stride16_share_median=float(np.median([r["stride16_share"] for r in selection])),
                    stride32_share_median=float(np.median([r["stride32_share"] for r in selection])),
                    k_range=[min(r["K"] for r in selection),max(r["K"] for r in selection)],
                    zero_k=sum(r["K"]==0 for r in selection))
    result = dict(independent_numeric_cases=len(cases), original_geometry_rows=len(errors),
                  max_distance_abs_difference=max(errors), verified_delta_ap_rows=len(rows),
                  stage_summaries={step:stats_for(step) for step in STEPS},
                  image_deletion={side:dict(tests=sum(r["side"]==side for r in jackknife),
                                            changed=sum(r["side"]==side and r["changed"] for r in jackknife))
                                  for side in ("target","donor")})
    save_json(OUT/"geometry_verification.json",result)
    print(result,flush=True)


STEPS = (2,4,8)

if __name__ == "__main__":
    main()
