"""Rebuild xBD box identities from original annotations and save a visual audit."""
import argparse
from collections import Counter, defaultdict
import importlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from common import DEFAULT_RUN, read_csv, read_json, repo_python, save_csv, save_json
from detector_smoke import overlay
from freeze import validate_lock


def main(run):
    validate_lock(run)
    repo_python(run)
    convert = importlib.import_module("04_transfer_splits").convert
    rows = read_csv("results/h1_test/tiles.csv")
    by_parent = defaultdict(list)
    by_target = defaultdict(list)
    for row in rows:
        by_parent[row["parent"]].append(row)
        by_target[row["target"]].append(row)
    output=run/"label_audit"
    output.mkdir(exist_ok=True)

    all_boxes=[]
    edge_counts=Counter()
    stats=Counter()
    for parent, tiles in by_parent.items():
        source=Path("data/raw/xbd/test/labels")/f"{parent}_post_disaster.json"
        raw=read_json(source)
        if raw["metadata"]["img_name"]!=f"{parent}_post_disaster.png":
            raise ValueError(f"Wrong original annotation: {source}")
        reconstructed=[[] for _ in range(4)]
        for j,feature in enumerate(raw["features"]["xy"]):
            uid=feature["properties"].get("uid")
            local=convert([feature],stats)
            for i,boxes in enumerate(local):
                if boxes:
                    reconstructed[i].append((uid,j,boxes[0].split()))
        for tile in tiles:
            i=int(tile["quadrant"])
            labels=reconstructed[i]
            arr=np.asarray([r[2] for r in labels],dtype=np.float32).reshape(-1,5)
            with np.load(tile["file"],allow_pickle=False) as archive:
                np.testing.assert_array_equal(arr,archive["truth"])
            for (uid,j,_), (_,x,y,w,h) in zip(labels,arr):
                edge=bool(min(x-w/2,y-h/2,1-x-w/2,1-y-h/2)<1e-6)
                edge_counts[tile["file"]]+=edge
                all_boxes.append(dict(target=tile["target"],parent=parent,quadrant=i,
                                      annotation_uid=uid,annotation_index=j,
                                      parent_scoped_id=f"{parent}/{uid if uid else j}",
                                      x_center=float(x),y_center=float(y),width=float(w),height=float(h),
                                      touches_tile_edge=edge))
    save_csv(output/"annotation_identities.csv",all_boxes)
    rng=np.random.default_rng(20261219)
    sample=[("random_in_grid", values[int(rng.integers(len(values)))]) for values in by_target.values()]
    sample.append(("most_labels",max(rows,key=lambda r:int(r["boxes"]))))
    sample.append(("most_edge_boxes",max(rows,key=lambda r:edge_counts[r["file"]])))
    sample.append(("background",next(r for r in rows if not int(r["boxes"]))))
    sheet=Image.new("RGB",(1050,1095),"#ECEFF1")
    json_sample=[]
    for index,(reason,tile) in enumerate(sample):
        name=f"tile_{index:02d}.png"
        with np.load(tile["file"],allow_pickle=False) as archive:
            overlay(archive["image"],[],archive["truth"],output/name)
        x,y=350*(index%3),365*(index//3)
        with Image.open(output/name) as image:
            sheet.paste(image.resize((340,340)),(x+5,y+5))
        ImageDraw.Draw(sheet).text((x+7,y+348),f"{tile['target']} | {reason} | {tile['boxes']} boxes",fill="#17242A")
        json_sample.append(dict(reason=reason,overlay=name,**tile))
    sheet.save(output/"contact_sheet.png")
    save_csv(output/"audit_sample.csv",json_sample)
    save_json(output/"audit.json",dict(verified_tiles=len(rows),verified_boxes=len(all_boxes),
              parent_scoped_ids=len({r["parent_scoped_id"] for r in all_boxes}),visual_audit_seed=20261219,
              tiles_in_contact_sheet=len(sample),source="xBD original footprint annotations",
              missing_source_uids=sum(r["annotation_uid"] is None for r in all_boxes),
              persistent_cross_acquisition_identity_verified=False,conversion=dict(stats)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    main(parser.parse_args().run.resolve())
