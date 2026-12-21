"""Compute source statistics and frozen feature cache, using California TRAIN only for fitting."""
from kaho_tta import System,cfg,identity,out,root,statistics,quadratic
from kaho_source import load_data,predict
import torch,json,numpy as np


def main():
    out.mkdir(exist_ok=True,parents=True)
    root.mkdir(exist_ok=True,parents=True)
    net = System()
    x,_,rows = load_data("TRAIN")
    net.bypass = True
    with torch.no_grad():
        collection = {}
        for batch in x.split(4):
            for k,v in net.observe(batch.float()/255).items():
                collection.setdefault(k,[]).append(v)
        feats = {k:torch.cat(v) for k,v in collection.items()}
        stats = statistics(feats)
        groups = {}
        for i,r in enumerate(rows):
            groups.setdefault(r["parent_id"],[]).append(i)
        complete = [idx for idx in groups.values() if len(idx)==4]
        descriptors = torch.cat([feats[str(k)] for k in cfg["layers"]],1)[complete].mean(1)
        mu = {k:s["mean"] for k,s in stats.items()}
        distances = []
        for idx in complete:
            dist = 0.
            for layer in cfg["layers"]:
                k = str(layer)
                mu[k] = mu[k]+cfg["rho"]*(feats[k][idx].mean(0)-mu[k])
                dist += quadratic(mu[k]-stats[k]["mean"],stats[k]["precision"]).item()
            distances.append(dist)
        ref = float(np.mean(distances))
        if not np.isfinite(ref) or ref<=0:
            raise ValueError("Bad source divergence")
        torch.save(dict(identity=identity,stats=stats,ref=ref,descriptor=descriptors.cpu(),
                        source_ids=[rows[idx[0]]["parent_id"] for idx in complete]),root/"source_stats.pt")
        info = dict(reference=ref,complete_train_parents=len(complete),
                    counts={k:s["count"] for k,s in stats.items()})
        print(info,flush=True)
        del x
        x,labels,rows = load_data("ADAPT")
        if labels or len(x)!=96:
            raise ValueError("Adaptation must be unlabeled")
        before = predict(net,x)
        chunks = []
        for batch in x.split(4):
            net(batch.float()/255)
            chunks.append(torch.cat([net.features[str(k)].mean((2,3)) for k in cfg["layers"]],1).mean(0))
        ids = [r["parent_id"] for r in rows[::4]]
        if len(set(ids))!=24 or any((r["parent_id"],int(r["quadrant"]))!=(ids[i//4],i%4) for i,r in enumerate(rows)):
            raise ValueError("Unexpected parent order")
        np.savez(out/"adapt_h0.npz",ids=ids,features=torch.stack(chunks).cpu().numpy())
        net.bypass = False
        after = predict(net,x)
        if len(after)!=96 or any(not np.array_equal(a,b) for a,b in zip(before,after)):
            raise ValueError("Nonzero initial residual")
        info.update(zero_residual_matches=len(after),identity=identity)
        (out/"reference.json").write_text(json.dumps(info,indent=2))
        print(info,flush=True)


if __name__=="__main__":
    main()
