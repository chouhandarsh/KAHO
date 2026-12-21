"""Assemble the static manuscript and data-driven LaTeX tables from audited artifacts."""
from pathlib import Path
import csv,json,sys,shutil,hashlib,zipfile
import numpy as np
sys.path.insert(0,str(Path(".cache/report").resolve()))
import typst,pymupdf
base=Path("results")
out=base/"report"
tables=out/"tables"
figs=out/"figures"
for d in [tables,figs]:
    d.mkdir(exist_ok=True,parents=True)
def rows(path):
    with (base/path).open() as f:
        return list(csv.DictReader(f))
def obj(path):
    return json.loads((base/path).read_text())
def check(condition):
    if not condition:
        raise ValueError("Report does not match saved measurements")
check(obj("report/audit.json")["matched_donor_detections"]==7813)
defs={}
def tab(name,title,header,body):
    defs[name]=dict(header=header,body=body)
    def esc(s):
        return str(s).replace("%",r"\%").replace("–","--").replace("−","-").replace("_",r"\_")
    lines=[r"\begin{table*}[tbp]",r"\centering\small",r"\caption{"+esc(title)+"}",r"\label{tab:kaho-"+name+"}",
           r"\begin{tabular}{l"+"r"*(len(header)-1)+"}",r"\hline"]
    for i,row in enumerate([header]+body):
        check(len(row)==len(header))
        lines.append(" & ".join(map(esc,row))+r" \\")
        if i==0: lines.append(r"\hline")
    lines.extend([r"\hline",r"\end{tabular}",r"\end{table*}"])
    (tables/(name+".tex")).write_text("\n".join(lines)+"\n",encoding="utf8")
splits=obj("transfer/splits/summary.json")
tab("splits","Disjoint source and target partitions. Unlabeled roles have no box count.",
    ["Role","Parents","Groups","Tiles","Boxes"],[[k,*[str(splits[k].get(c,"–")) for c in ("parents","components","tiles","boxes")]]
    for k in ["TRAIN","SOURCE_VAL","ADAPT","DESC_B","VAL","TEST","STREAM"]])
metrics=["map50","map50_95","precision","recall"]
def avg(records,k):
    return float(np.mean([float(r[k]) for r in records]))
def fmt(v): return f"{100*v:.2f}"
fixed=rows("knowledge_transfer/results.csv")
summary=obj("knowledge_transfer/summary.json")
body=[]
for arm,name in zip(["A","B","C_before","C_after"],["A   Source","B   Donor","C   Before","C   After"]):
    vals=[avg([r for r in fixed if r["model"]==arm],k) for k in metrics]
    np.testing.assert_allclose(vals,[summary["means"][arm][k] for k in metrics],atol=1e-12,rtol=0)
    body.append([name,*map(fmt,vals)])
header=["Detector","AP50","AP50–95","Precision","Recall"]
tab("handoff","Fixed Florence building detection scores in percent. Means over three donor orders.",header,body)
d=rows("knowledge_transfer/differences.csv")
ci=np.percentile(np.loadtxt(base/"knowledge_transfer/bootstrap.csv",delimiter=",",skiprows=1),[2.5,97.5],axis=0).T
np.testing.assert_allclose(ci,list(obj("knowledge_transfer/bootstrap.json")["percentile_95_pp"].values()))
tab("gains","Donor minus source AP in percentage points. Paired 95 percent percentile intervals.",
    ["Metric","1729","2718","31415","Mean","95% interval"],
    [[label,*[f'{float(r[k+"_adapt_pp"]):+.3f}' for r in d],f'{avg(d,k+"_adapt_pp"):+.3f}',f"[{lo:.2f}, {hi:.2f}]"]
     for label,k,(lo,hi) in zip(["AP50","AP50–95"],metrics,ci)])
stream=rows("replacement/results.csv")
arms=["conventional","kaho","uninterrupted"]
names=["Conventional","KAHO","Uninterrupted"]
def streamavg(w,a,k):
    return avg([r for r in stream if r["arm"]==a and r["window"]==w],k)
for r in rows("replacement/means.csv"):
    for k in metrics:
        check(abs(float(r[k])-streamavg(r["window"],r["arm"],k))<1e-12)
tab("stream","Pooled pre-update building detection scores in percent on 12 stream parents.",header,
    [[n,*[fmt(streamavg("pooled",a,k)) for k in metrics]] for n,a in zip(names,arms)])
tab("windows","AP50–95 in percent on overlapping reporting windows. Each window pools its original predictions.",
    ["Parents","Boxes",*names],[[label,next(r["boxes"] for r in stream if r["window"]==w),
      *[fmt(streamavg(w,a,"map50_95")) for a in arms]] for w,label in
      zip(["immediate","subsequent","early","middle","late"],["1","2–12","1–4","5–8","9–12"])])
timing=rows("knowledge_transfer/timing.csv")
check(len(timing)==30)
body=[]
for label,k in zip(["Encode payload","Decode payload","Restore and verify","Combined payload","Encode full state","Decode full state"],summary["median_ms"]):
    vals=np.array([float(r[k]) for r in timing])
    check(abs(np.median(vals)-summary["median_ms"][k])<1e-10)
    body.append([label,*[f"{v:.3f}" for v in np.percentile(vals,[25,50,75])]])
tab("timing","Processing time in milliseconds over 30 warmed cycles. Full state decoding ends on CPU.",
    ["Operation","Q1","Median","Q3"],body)
tab("network","Ideal one-way transmission in milliseconds. No network measurements.",
    ["Link (Mbps)","Payload","Full state"],[[r["mbps"],f'{float(r["payload_ms"]):,.3f}',f'{float(r["full_ms"]):,.3f}']
    for r in rows("knowledge_transfer/estimated_network.csv")])
last=[r for r in rows("continual_tta/checkpoints.csv") if r["step"]=="24"]
tab("adaptation","Donor diagnostics at step 24. Loss is measured before the final update.",
    ["Seed","Updates","Regions","Empty steps","Online loss","Frozen loss"],
    [[r["seed"],r["updates"],r["objects"],r["empty_steps"],f'{float(r["final_image_loss"]):.2f}',f'{s["last_frozen"]:.2f}']
    for r,s in zip(last,obj("continual_tta/diagnostics.json"))])
(out/"tables.json").write_text(json.dumps(defs,ensure_ascii=False,indent=2),encoding="utf8")
for folder,charts in [("similarity",["similarity"]),("source_training",["validation"]),("continual_tta",["alignment"]),
                      ("knowledge_transfer",["accuracy","gain","size"]),("replacement",["cumulative","windows"])]:
    for name in charts:
        for ext in ("pdf","png"):
            shutil.copyfile(base/folder/(name+"."+ext),figs/(name+"."+ext))
doc=out/"KAHO_validation.pdf"
doc.write_bytes(typst.compile(str(out/"KAHO_validation.typ"),root=str(out.resolve())))
with pymupdf.open(doc) as pdf:
    print(len(pdf),"pages")
    for i,page in enumerate(pdf):
        print(i+1,len(page.get_text()),page.get_text()[:90])
        page.get_pixmap(matrix=pymupdf.Matrix(.65,.65)).save(f"tmp/report{i+1}.png")
    check(len(pdf)==6)
    for pg in pdf:
        check(all(-1<=w[0] and w[2]<=pg.rect.width+1 for w in pg.get_text("words")))
print(doc,doc.stat().st_size)
