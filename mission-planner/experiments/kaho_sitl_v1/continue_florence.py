"""Reproduce the historical Florence stream in an isolated output folder."""
import argparse
import gc
import importlib
from pathlib import Path

from common import DEFAULT_RUN, digest, read_csv, repo_python, save_csv, save_json
from freeze import validate_lock


def precision_fields(output):
    for name in ("results.csv","cumulative.csv","parents.csv"):
        original=read_csv(output/name)
        for row in original:
            if int(row["detections"])==0:
                row["precision"]=None
        save_csv(output/name,original)
    rows=read_csv(output/"results.csv")
    means=read_csv(output/"means.csv")
    for row in means:
        values=[r["precision"] for r in rows if (r["window"],r["arm"])==(row["window"],row["arm"])]
        if not all(values):
            row["precision"]=None
    save_csv(output/"means.csv",means)
    diffs=read_csv(output/"differences.csv")
    for row in diffs:
        arms=("kaho",row["comparison"].removeprefix("kaho_minus_"))
        relevant=[r["precision"] for r in rows if (r["seed"],r["window"])==(row["seed"],row["window"])
                  and r["arm"] in arms]
        if not all(relevant):
            row["precision_pp"]=None
    save_csv(output/"differences.csv",diffs)


def main(run):
    validate_lock(run)
    repo_python(run)
    import torch
    from kaho_source import load_data
    from kaho_tta import identity
    from kaho_similarity import check_partition

    module = importlib.import_module("08_stream")
    output = run / "historical_florence_reproduction"
    output.mkdir(exist_ok=True)
    module.out = output
    inputs = ["scripts/08_stream.py", "scripts/07_transfer.py", "configs/08_stream.yaml",
              "results/transfer/splits/parents.csv", "results/transfer/splits/tiles.csv",
              "checkpoints/tta/source_stats.pt", "results/continual_tta/summary.json"]
    inputs.extend(f"checkpoints/tta/adapter_{seed}_24.kaho" for seed in module.seeds)
    save_json(output/"input_hashes.json",{path:digest(path) for path in inputs})
    parents = read_csv("results/transfer/splits/parents.csv")
    for row in parents:
        for edge in ("west","east","north","south"):
            row[edge]=float(row[edge])
    check_partition(parents)
    images, labels, rows = load_data("STREAM")
    adapt, adapt_labels, adapt_rows = load_data("ADAPT")
    reference = torch.load("checkpoints/tta/source_stats.pt", map_location="cuda", weights_only=True)
    if adapt_labels or reference["identity"]!=identity:
        raise ValueError("Wrong adaptation inputs")
    chunks = module.batches(rows)
    if {p for p,_,_ in chunks}!={r["parent_id"] for r in parents if r["role"]=="STREAM"}:
        raise ValueError("Stream role mismatch")
    save_csv(output/"frame_index.csv",rows)
    logs=[]
    for seed in module.seeds:
        states=module.start(seed,reference,adapt,adapt_rows)
        logs.extend(module.stream(seed,states,images,chunks))
        save_csv(output/"updates.csv", logs)
        del states
        gc.collect()
    module.score(labels,rows)
    precision_fields(output)
    data=read_csv(output/"cumulative.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4))
    for arm in module.arms:
        means=[100*sum(float(r["map50_95"]) for r in data if r["arm"]==arm and int(r["end"])==i)/len(module.seeds)
               for i in range(1,len(chunks)+1)]
        ax.plot(range(1,len(chunks)+1),means,marker="o",label=arm)
    ax.set(xlabel="Satellite originals processed",ylabel="Cumulative AP50–95 (%)",title="Florence historical stream reproduction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output/"replacement_over_time.png",dpi=170)
    plt.close(fig)
    save_json(output/"run.json",dict(classification="historical xBD reproduction",
              seed_orders=module.seeds, independent_acquisitions=1, parents=len(chunks), frames=len(images),
              model_updates={arm:sum(r["updated"] for r in logs if r["arm"]==arm) for arm in module.arms},
              gpu=torch.cuda.get_device_name(),labels_not_provided_to_adaptation=True,
              precision_when_no_detections="undefined"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    parser.add_argument("--normalize-precision-only",action="store_true")
    args=parser.parse_args()
    if args.normalize_precision_only:
        precision_fields(args.run.resolve()/"historical_florence_reproduction")
    else:
        main(args.run.resolve())
