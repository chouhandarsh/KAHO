"""Event influence, complete matrices, policy counterfactuals and donor consistency."""
from collections import defaultdict
from itertools import combinations

import numpy as np

from audit_common import BASE, OUT, REPO, RUN, protect, read_csv, read_json, save_csv, save_json
from analyze import Bootstrap, average_ranks, group, spearman


KEYS = ("site","target","handoff","receiver")
POLICIES = (
    "no_transfer", "random_donor", "highest_compatibility", "lowest_compatibility",
    "most_recent", "threshold_only_reference", "positive_delta_k", "positive_delta_k_only_sensitivity",
    "random_match_gate", "random_match_rate", "offline_oracle",
)


def mean(x):
    values = list(x)
    return float(np.mean(values)) if values else None


def matrix():
    results = read_csv(BASE/"donor_matrix.csv")
    for r in results:
        for key in ("K_Bk","K_own","DeltaK","DeltaAP_pp","AP_own","AP_after","cutoff"):
            r[key] = float(r[key])
        r["archived_package_timestamp_ns"] = int(r["archived_package_timestamp_ns"])
        r["seed"] = int(r["seed"])
    return results


def rankings(rows, boot):
    rank_rows=[]
    for key, values in group(rows,*KEYS).items():
        x,y=[r["DeltaK"] for r in values],[r["DeltaAP_pp"] for r in values]
        rho=spearman(x,y)
        if not np.isclose(rho,spearman([r["K_Bk"] for r in values],[r["AP_after"] for r in values])):
            raise ValueError("Fixed own baseline changed the donor ranks")
        rank_rows.append(dict(zip(KEYS,key),groupsize=len(values),rho=rho))
    for key, values in group(rank_rows,"target","handoff").items():
        if len(values)!=2 or abs(values[0]["rho"]-values[1]["rho"])>1e-12:
            raise ValueError("Receiver changes within-group ranking despite fixed donor outcomes")
    primary = boot.scalar({site:mean(r["rho"] for r in g) for (site,),g in group(rank_rows,"site").items()})
    archived=read_json(BASE/"ranking.json")["primary"]
    np.testing.assert_allclose([primary[k] for k in ("estimate","lower","upper")],
                               [archived[k] for k in ("estimate","lower","upper")],rtol=0,atol=1e-12)
    event_rows=[]
    for (site,),g in group(rank_rows,"site").items():
        remaining=[r for r in rank_rows if r["site"]!=site]
        remaining_event={s:mean(r["rho"] for r in items) for (s,),items in group(remaining,"site").items()}
        interval=Bootstrap(sorted(remaining_event),2000,12017).scalar(remaining_event)
        event_rows.append(dict(site=site,event_rho=mean(r["rho"] for r in g),
                               unique_target_order_groups=len({(r["target"],r["handoff"]) for r in g}),
                               reported_receiver_groups=len(g), leave_one_event_out=interval["estimate"],
                               loo_lower=interval["lower"],loo_upper=interval["upper"]))
    save_csv(OUT/"rank_fixed_groups.csv",rank_rows)
    save_csv(OUT/"event_and_leave_one_out.csv",event_rows)
    save_json(OUT/"h1_reproduction.json",dict(**primary,receiver_groups=len(rank_rows),
              unique_target_order_groups=len({(r["target"],r["handoff"]) for r in rank_rows})))


def donor_target(rows):
    legacy=REPO/"results/h1/compatibility.csv"
    all_scores=group(read_csv(legacy),"target","donor")
    archive=group(read_csv(BASE/"evaluations.csv"),"target","model")
    external=group(rows,"target","donor","receiver")
    outcomes=[]
    for (target,donor), items in sorted(all_scores.items()):
        fresh=external.get((target,donor,"fresh"),[])
        adapted=external.get((target,donor,"adapted"),[])
        if fresh:
            fresh_gain=mean(r["DeltaAP_pp"] for r in fresh)
            adapted_gain=mean(r["DeltaAP_pp"] for r in adapted)
            absolute=mean(r["AP_after"] for r in fresh)
            eligibility="external"
        elif target==donor and (target,donor) in archive:
            absolute=mean(float(r["map50_95"]) for r in archive[target,donor])
            fresh_gain=100*(absolute-float(archive[target,"source"][0]["map50_95"]))
            adapted_gain=0.
            eligibility="own checkpoint; excluded from donor ranking"
        else:
            absolute=fresh_gain=adapted_gain=None
            eligibility="validation target; no complete run_001 TEST outcome"
        outcomes.append(dict(target=target,donor=donor,mean_K=mean(float(r["K"]) for r in items),
                             AP_after=absolute,fresh_gain_pp=fresh_gain,adapted_gain_pp=adapted_gain,
                             role=eligibility))
    save_csv(OUT/"complete_donor_target_matrix.csv",outcomes)


def secondary_endpoints(rows,boot):
    result=[]
    for outcome in ("AP50","precision","recall"):
        per_event=defaultdict(list)
        for (site,target,seed),values in group([r for r in rows if r["receiver"]=="fresh"],"site","target","seed").items():
            candidates=[(r["K_Bk"],float(r[outcome+"_after"])-float(r[outcome+"_own"]))
                        for r in values if r[outcome+"_after"]!="" and r[outcome+"_own"]!=""]
            assoc=spearman([p[0] for p in candidates],[p[1] for p in candidates])
            if assoc is not None:
                per_event[site].append(assoc)
        stats=boot.scalar({site:mean(items) for site,items in per_event.items()})
        result.append(dict(endpoint=outcome,defined_groups=sum(map(len,per_event.values())),**stats))
    save_csv(OUT/"secondary_endpoints.csv",result)
    cap=[]
    for (target,),g in group(read_csv(RUN/"satellite_frame_index.csv"),"target").items():
        counts=[int(r["boxes"]) for r in g]
        total=sum(counts)
        missed=sum(max(n-100,0) for n in counts)
        cap.append(dict(target=target,labels=total,tiles=len(counts),tiles_above_cap=sum(n>100 for n in counts),
                        minimum_unmatchable_under_AP100=missed,max_possible_recall=(total-missed)/total))
    save_csv(OUT/"detection_cap_exposure.csv",cap)


def counterfactual(block, rate):
    ranked=sorted(block,key=lambda r:(-r["K_Bk"],r["donor"]))
    highest=ranked[0]
    absolute=highest["K_Bk"]>=highest["cutoff"]
    positive=highest["DeltaK"]>0
    gate=absolute and positive
    best=min(block,key=lambda r:(-r["DeltaAP_pp"],r["donor"]))
    choices=dict(
        no_transfer=(0,[]),
        random_donor=(1,block),
        highest_compatibility=(1,[highest]),
        lowest_compatibility=(1,[min(block,key=lambda r:(r["K_Bk"],r["donor"]))]),
        most_recent=(1,[min(block,key=lambda r:(-r["archived_package_timestamp_ns"],r["donor"]))]),
        threshold_only_reference=(int(absolute),[highest]),
        positive_delta_k=(int(gate),[highest]),
        positive_delta_k_only_sensitivity=(int(positive),[highest]),
        random_match_gate=(int(gate),block),
        random_match_rate=(rate,block),
        offline_oracle=(int(best["DeltaAP_pp"]>0),[best]),
    )
    oracle=max(0,best["DeltaAP_pp"])
    for name in POLICIES:
        p,pool=choices[name]
        outcome=[r["DeltaAP_pp"] for r in pool]
        gain=p*mean(outcome) if p else 0.
        harm=p*mean(v<0 for v in outcome) if p else 0.
        yield dict(**{key:highest[key] for key in KEYS},policy=name,transfer=p,harm_per_decision=harm,
                   expected_zero_accepted=p*mean(v==0 for v in outcome) if p else 0.,gain_pp=gain,
                   regret_pp=oracle-gain,choice_set="|".join(r["donor"] for r in pool) if p else "")


def policy(rows, boot):
    blocks=group(rows,*KEYS)
    gates=defaultdict(list)
    for key, block in blocks.items():
        top=min(block,key=lambda r:(-r["K_Bk"],r["donor"]))
        gates[key[0],key[3]].append(top["DeltaK"]>0 and top["K_Bk"]>=top["cutoff"])
    rates={key:mean(x) for key,x in gates.items()}
    decisions=[r for key,block in blocks.items() for r in counterfactual(block,rates[key[0],key[3]])]
    save_csv(OUT/"policy_decisions.csv",decisions)
    merged=[]
    paired=[]
    for state in ("combined","fresh","adapted"):
        scoped=[r for r in decisions if state=="combined" or r["receiver"]==state]
        by=group(scoped,"policy")
        policy_site={}
        for name in POLICIES:
            data=by[name,]
            site=group(data,"site")
            fields=("transfer","harm_per_decision","gain_pp","regret_pp","expected_zero_accepted")
            average={key:{s:mean(r[key] for r in g) for (s,),g in site.items()} for key in fields}
            policy_site[name]=average
            stats={key:boot.scalar(values) for key,values in average.items()}
            stats["harm_among_accepted"]=boot.conditional(average["harm_per_decision"],average["transfer"])
            merged.append(dict(receiver=state,policy=name,decisions=len(data),
                               raw_expected_transfers=sum(r["transfer"] for r in data),
                               raw_expected_harmful=sum(r["harm_per_decision"] for r in data),
                               **{f"{key}_{part}":v[part] for key,v in stats.items() for part in ("estimate","lower","upper")}))
        pairs=[("positive_delta_k",name) for name in
               ("highest_compatibility","threshold_only_reference","random_match_gate","random_match_rate")]
        pairs.extend([("lowest_compatibility","highest_compatibility"),("highest_compatibility","random_donor")])
        for candidate,baseline in pairs:
            for outcome in ("gain_pp","harm_per_decision","transfer"):
                a,b=policy_site[candidate][outcome],policy_site[baseline][outcome]
                paired.append(dict(receiver=state,comparison=candidate+"_minus_"+baseline,outcome=outcome,
                                   **boot.scalar({site:a[site]-b[site] for site in a})))
    save_csv(OUT/"policy_summary.csv",merged)
    save_csv(OUT/"policy_paired_differences.csv",paired)


def donors(rows):
    observed = []
    for _,values in group(rows,*KEYS).items():
        gains = np.array([r["DeltaAP_pp"] for r in values])
        ranks = average_ranks(-gains)
        for r,rank in zip(values,ranks):
            observed.append(dict(**r,rank=float(rank),centered_gain=float(r["DeltaAP_pp"]-gains.mean())))
    results=[]
    site_results=[]
    for (receiver,donor),values in group(observed,"receiver","donor").items():
        events=group(values,"site")
        summaries=[]
        for (site,),g in events.items():
            record=dict(receiver=receiver,donor=donor,site=site,outcomes=len(g),
                        gain_pp=mean(r["DeltaAP_pp"] for r in g),centered_gain_pp=mean(r["centered_gain"] for r in g),
                        mean_rank=mean(r["rank"] for r in g),harm=mean(r["DeltaAP_pp"]<0 for r in g),
                        winner_share=mean(r["rank"]==1 for r in g))
            summaries.append(record)
            site_results.append(record)
        results.append(dict(receiver=receiver,donor=donor,eligible_events=len(events),comparisons=len(values),
                            positive_events=sum(s["gain_pp"]>0 for s in summaries),
                            above_peer_mean_events=sum(s["centered_gain_pp"]>0 for s in summaries),
                            **{key:mean(r[key] for r in summaries) for key in
                               ("gain_pp","centered_gain_pp","mean_rank","harm","winner_share")}))
    save_csv(OUT/"donor_by_event.csv",site_results)
    save_csv(OUT/"donor_consistency.csv",results)
    comparisons=defaultdict(list)
    for key,g in group(rows,*KEYS).items():
        for p,q in combinations(sorted(g,key=lambda r:r["donor"]),2):
            comparisons[key[3],p["donor"],q["donor"]].append((key[0],p["DeltaAP_pp"]-q["DeltaAP_pp"]))
    summary=[]
    for (state,a,b),pairs in comparisons.items():
        event=defaultdict(list)
        for name,value in pairs:
            event[name].append(value)
        values=[mean(g) for g in event.values()]
        summary.append(dict(receiver=state,donor_a=a,donor_b=b,common_events=len(values),
                            a_better_events=sum(v>0 for v in values),ties=sum(v==0 for v in values),
                            mean_ap_advantage_a_pp=mean(values)))
    save_csv(OUT/"donor_matched_pairs.csv",summary)

    events = group([r for r in rows if r["receiver"]=="fresh"],"site")
    omission=[]
    for donor in sorted({r["donor"] for r in rows}):
        per_event={}
        for (site,),local in events.items():
            values=[]
            for g in group(local,"target","handoff").values():
                kept=[r for r in g if r["donor"]!=donor]
                values.append(spearman([r["K_Bk"] for r in kept],[r["DeltaAP_pp"] for r in kept]))
            per_event[site]=mean(v for v in values if v is not None)
        omission.append(dict(omitted_donor=donor,mean_rho=mean(per_event.values()),**per_event))
    save_csv(OUT/"leave_one_donor_out.csv",omission)

    # Descriptive adjustment for persistent donor rank. Receiver centering makes AP offsets immaterial.
    for_state=[r for r in observed if r["receiver"]=="fresh"]
    unique=sorted({(r["target"],r["seed"]) for r in for_state})
    names=sorted({r["donor"] for r in for_state})
    X=[]
    ranks_k=[]
    ranks_g=[]
    for key, items in sorted(group(for_state,"target","seed").items()):
        a=average_ranks([r["K_Bk"] for r in items])
        b=average_ranks([r["DeltaAP_pp"] for r in items])
        for r,i,j in zip(items,a,b):
            X.append([int(key==g) for g in unique]+[int(r["donor"]==d) for d in names])
            ranks_k.append(i)
            ranks_g.append(j)
    X=np.asarray(X)
    x,y=np.array(ranks_k),np.array(ranks_g)
    fitted_x=X@np.linalg.lstsq(X,x,rcond=None)[0]
    fitted_y=X@np.linalg.lstsq(X,y,rcond=None)[0]
    save_json(OUT/"identity_adjustment.json",dict(
        note="Descriptive partial rank association; fixed decision and donor intercepts; not a new selection rule",
        blocks=len(unique),raw_rank_correlation=float(np.corrcoef(x,y)[0,1]),
        partial_rank_correlation=float(np.corrcoef(x-fitted_x,y-fitted_y)[0,1]),
        ap_rank_variance_explained_by_donor_and_block=float(1-np.sum((y-fitted_y)**2)/np.sum((y-y.mean())**2)),
    ))


if __name__=="__main__":
    protect()
    data=matrix()
    boot=Bootstrap(sorted({r["site"] for r in data}),2000,12017)
    rankings(data,boot)
    donor_target(data)
    secondary_endpoints(data,boot)
    policy(data,boot)
    donors(data)
    print("Verified event estimates, matrices, policy counterfactuals and donor effects",flush=True)
