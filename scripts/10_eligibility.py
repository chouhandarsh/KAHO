"""Metadata-first H1 feasibility dry run. No model, optimization or split promotion."""
import csv,json,hashlib,importlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from kaho_similarity import components,check_partition

cfg=json.loads(Path("configs/10_audit.yaml").read_text(encoding="utf-8-sig"))
prep=importlib.import_module("04_transfer_splits")
minimum=prep.CFG["min_components"]
positive=prep.CFG["min_positive_parents_labeled"]
out=Path("results/h1_audit")


def read(path):
    with open(path,encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name,rows):
    with (out/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(rows):
    check_partition(rows)
    seen={}
    for r in rows:
        for v in r["pixels"]:
            if v!="blank" and seen.setdefault(v,r["role"])!=r["role"]:
                raise ValueError("Cross-role RGB quadrant reuse "+r["parent_id"])


def assign(domain,groups):
    # No label access here. Take one complete, nonoverlapping original per unlabeled observation.
    rng=np.random.default_rng([cfg["seed"],int(hashlib.sha256(domain.encode()).hexdigest()[:8],16)])
    rng.shuffle(groups)
    single=[g for g in groups if len(g)==1 and "blank" not in g[0]["pixels"]]
    if len(groups)<4*minimum or len(single)<2*minimum:
        raise ValueError("Insufficient components or complete singleton parents in "+domain)
    chosen={g[0]["parent_id"] for g in single[:2*minimum]}
    remaining=[g for g in groups if g[0]["parent_id"] not in chosen]
    sizes=[single[:minimum],single[minimum:2*minimum],remaining[::2],remaining[1::2]]
    for role,subset in zip(cfg["roles"],sizes):
        for g in subset:
            for r in g:
                r.update(domain=domain,split=role,role=domain+"/"+role,
                         target="validation" if r["event"] in cfg["validation_events"] else "test")


def main():
    rows=read("audit/xbd/parents.csv")
    pixels=read(out/"pixels.csv")
    prior={r["parent_id"]:r for r in read("results/transfer/splits/parents.csv")}
    old={r["parent_id"]:r for r in read("results/similarity/manifest.csv")}
    if len(rows)!=len(pixels) or len(rows)!=933 or len(prior)!=409:
        raise ValueError("Inventory coverage")
    for r,p in zip(rows,pixels):
        pid=r["parent_id"]
        if p["parent_id"]!=pid or any(r[k]!=old[pid][k] for k in old[pid] if k in r):
            raise ValueError("Diagnostic manifest mismatch")
        if pid in prior and any(r[k]!=prior[pid][k] for k in r):
            raise ValueError("Pilot mismatch")
        if pid not in prior and old[pid]["role"]!="OTHER_RESERVED":
            raise ValueError("Unaccounted diagnostic exposure")
        for k in ("west","east","north","south"):
            r[k]=float(r[k])
        r.update(sensor=p["sensor"],pixels=[p["tile"+str(i)] for i in range(4)],
                 role="prior/"+prior[pid]["role"] if pid in prior else "unused/"+r["post_catalog"])
    verify(rows)
    by_id={r["parent_id"]:r for r in rows}
    for t in read("results/transfer/splits/tiles.csv"):
        if by_id[t["parent_id"]]["pixels"][int(t["quadrant"])]!=t["rgb_sha256"]:
            raise ValueError("Prior tile mismatch")
    cats=defaultdict(list)
    for g in components(rows)[0]:
        if len({(r["event"],r["post_catalog"]) for r in g})!=1:
            raise ValueError("Overlap crosses acquisitions")
        for r in g:
            r["group"]=g[0]["parent_id"]
        cats[g[0]["event"],g[0]["post_catalog"]].append(g)
    catalog,plans=[],{}
    for (e,c),groups in sorted(cats.items()):
        parents=[r for g in groups for r in g]
        single=sum(len(g)==1 and "blank" not in g[0]["pixels"] for g in groups)
        reason=("source" if e==cfg["source"] else "previous target" if e==cfg["previous_target"]
                else "too few groups" if len(groups)<4*minimum else "too few singletons" if single<2*minimum else "candidate")
        catalog.append(dict(event=e,hazard=parents[0]["disaster_type"],catalog=c,sensor=parents[0]["sensor"],
                            parents=len(parents),groups=len(groups),complete_singletons=single,
                            blank_quadrants=sum(r["pixels"].count("blank") for r in parents),status=reason))
        if reason!="candidate":
            continue
        if e==cfg["split_event"]:
            for g in groups:
                lo=min(r["south"] for r in g)
                hi=max(r["north"] for r in g)
                if lo<cfg["split_latitude"]<hi:
                    raise ValueError("Latitude cuts a footprint")
                name=e+("-south" if hi<=cfg["split_latitude"] else "-north")
                plans.setdefault(name,[]).append(g)
        else:
            if e in plans:
                raise ValueError("Ambiguous grid")
            plans[e]=groups
    save("acquisitions.csv",catalog)
    for d,groups in plans.items():
        assign(d,groups)
    verify(rows)
    candidates=[r for r in rows if "domain" in r]
    fields="parent_id event post_catalog domain target split group post_rgb_sha256".split()
    save("proposed_parents.csv",[{k:r[k] for k in fields} for r in candidates])
    counts=[]
    for d in sorted(plans):
        for role in cfg["roles"]:
            s=[r for r in candidates if r["domain"]==d and r["split"]==role]
            groups=len({r["group"] for r in s})
            record=dict(domain=d,target=s[0]["target"],split=role,parents=len(s),groups=groups,
                        tiles=sum(4-r["pixels"].count("blank") for r in s),positive_parents="",boxes="",eligible=groups>=minimum)
            if role in ("VAL","TEST"):
                pos=boxes=over=lost=peak=0
                limit=json.loads(Path("configs/05_source.yaml").read_text())["max_det"]
                for r in s:
                    ann=Path(r["post_image"].replace("/images/","/labels/")).with_suffix(".json")
                    labels=prep.convert(json.loads(ann.read_bytes())["features"]["xy"],Counter())
                    if any(v=="blank" and labels[i] for i,v in enumerate(r["pixels"])):
                        raise ValueError("Blank tile annotated "+r["parent_id"])
                    pos+=int(any(labels))
                    boxes+=sum(map(len,labels))
                    for tile in labels:
                        peak=max(peak,len(tile))
                        over+=int(len(tile)>limit)
                        lost+=max(0,len(tile)-limit)
                record.update(positive_parents=pos,boxes=boxes,eligible=groups>=minimum and pos>=positive,
                              max_boxes_per_tile=peak,tiles_over_cap=over,unreachable_at_cap=lost,
                              recall_ceiling=(boxes-lost)/boxes if boxes else None)
            else:
                record.update(max_boxes_per_tile="",tiles_over_cap="",unreachable_at_cap="",recall_ceiling="")
            counts.append(record)
    save("proposed_counts.csv",counts)
    summary=dict(pairs=len(rows),events=len({r["event"] for r in rows}),acquisitions=len(catalog),
                 prior_parents=len(prior),fresh_acquisitions=sum(r["status"]=="candidate" for r in catalog),
                 proposed_grids=len(plans),distinct_events=len({r["event"] for r in candidates}),
                 proposed_parents=len(candidates),reserved=len(rows)-len(prior)-len(candidates),
                 max_equal_groups=min(len(gs)//4 for gs in plans.values()),
                 proposed_tiles=sum(r["tiles"] for r in counts),failed_roles=[r for r in counts if not r["eligible"]],
                 validation=[d for d in plans if plans[d][0][0]["target"]=="validation"],
                 test=[d for d in plans if plans[d][0][0]["target"]=="test"],
                 verified_partition=True,approved=False)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    if summary["failed_roles"] or len(plans)<cfg["min_domains"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
