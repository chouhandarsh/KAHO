"""Evaluate the unlabeled probe as a retrospective signal, without fitting a selection rule."""
from collections import defaultdict
import math

from audit_common import BASE, OUT, read_csv, save_csv, verify_preserved
from analyze import Bootstrap, group, spearman


def main():
    verify_preserved()
    archive=[r for r in read_csv(BASE/"donor_matrix.csv") if r["receiver"]=="fresh"]
    data=read_csv(OUT/"unlabeled_probe.csv")
    index={(r["target"],r["model"],int(r["seed"])):r for r in data}
    if len(data)!=150 or len(index)!=150:
        raise ValueError("Incomplete unlabeled probe")
    boot=Bootstrap(sorted({r["site"] for r in archive}),2000,12017)
    details=[]
    for row in archive:
        key=row["target"],row["donor"],int(row["seed"])
        a=index[key]
        b=index[row["target"],"source",0]
        details.append(dict(site=row["site"],target=row["target"],seed=row["seed"],donor=row["donor"],
                            K_Bk=float(row["K_Bk"]),
                            favorable_discrepancy_change=float(b["discrepancy"])-float(a["discrepancy"]),
                            confident_foreground_count_change=int(a["confident_foreground"])-int(b["confident_foreground"]),
                            DeltaAP_pp=float(row["DeltaAP_pp"])))
    save_csv(OUT/"unlabeled_probe_pairs.csv",details)
    summary=[]
    sensitivity=[]
    for key in ("favorable_discrepancy_change","confident_foreground_count_change"):
        event=defaultdict(list)
        partial=defaultdict(list)
        no_matthew=defaultdict(list)
        for (site,*_),g in group(details,"site","target","seed").items():
            x=[r[key] for r in g]
            y=[r["DeltaAP_pp"] for r in g]
            k=[r["K_Bk"] for r in g]
            corr=spearman(x,y)
            if corr is not None:
                event[site].append(corr)
                a,b=spearman(x,k),spearman(y,k)
                if a is not None and b is not None and abs(a)<1-1e-12 and abs(b)<1-1e-12:
                    value=(corr-a*b)/math.sqrt((1-a*a)*(1-b*b))
                    partial[site].append(value)
            kept=[r for r in g if r["donor"]!="hurricane-matthew"]
            removed=spearman([r[key] for r in kept],[r["DeltaAP_pp"] for r in kept])
            if removed is not None:
                no_matthew[site].append(removed)
        means={e:sum(v)/len(v) for e,v in event.items()}
        summary.append(dict(indicator=key,**boot.scalar(means),defined_groups=sum(map(len,event.values()))))
        for label,source in (("partial_rank_given_K",partial),("without_Matthew",no_matthew)):
            estimates={e:sum(v)/len(v) for e,v in source.items()}
            sensitivity.append(dict(indicator=key,diagnostic=label,**boot.scalar(estimates),
                                    defined_groups=sum(map(len,source.values()))))
    save_csv(OUT/"unlabeled_probe_associations.csv",summary)
    save_csv(OUT/"unlabeled_probe_sensitivity.csv",sensitivity)
    print(summary,flush=True)


if __name__=="__main__":
    main()
