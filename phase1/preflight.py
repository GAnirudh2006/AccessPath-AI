"""ID-order permutation test and uniform sample of images without CVAT boxes."""
import argparse,csv,hashlib,json,random,zipfile
from pathlib import Path
from collections import Counter
import numpy as np

def rows(path):
    with path.open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))
def write(path,records):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n");w.writeheader();w.writerows(records)
def describe(d):
    return dict(pairs=len(d),mean=float(d.mean()),sd=float(d.std()),quantiles=dict(zip(["min","p05","p25","median","p75","p95","max"],np.quantile(d,[0,.05,.25,.5,.75,.95,1]).tolist())))
def main():
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    ev=Path(__file__).resolve().parents[1]/"phase0/evidence"
    a.out.mkdir(parents=True,exist_ok=True); photos=a.out/"empty_sample";photos.mkdir(exist_ok=True)
    data=sorted(rows(ev/"images.csv"),key=lambda r:int(r["photo_id"]))
    split={r["image"]:r["split"] for r in rows(ev/"frozen_split.csv")}
    seed=1729;rng=np.random.default_rng(seed)
    h=np.array([int(r["phash"],16) for r in data],dtype=np.uint64)
    order=np.arange(len(h));records=[];distribution=[]
    def sim(order):return 1-np.bitwise_count(h[order[1:]]^h[order[:-1]])/64
    observed=sim(order)
    random_order=rng.permutation(len(h));control=sim(random_order)
    for label,idx,s in [("adjacent",order,observed),("random",random_order,control)]:
        for i,j,x in zip(idx[:-1],idx[1:],s):
            records.append(dict(type=label,first=data[i]["image"],second=data[j]["image"],similarity=x))
        distribution.extend(dict(type=label,similarity=x,pairs=n) for x,n in sorted(Counter(s).items()))
    write(a.out/"pairs.csv",records);write(a.out/"distributions.csv",distribution)
    null=np.array([sim(rng.permutation(len(h))).mean() for _ in range(9999)])
    np.savetxt(a.out/"null_means.csv",null,header="mean_similarity",comments="")
    # Two-tailed permutation p, preserving pair overlap by permuting the whole sequence.
    pval=min(1,2*min(1+sum(null>=observed.mean()),1+sum(null<=observed.mean()))/(1+len(null)))
    empty=[r for r in data if sum(int(r[c]) for c in ("step","stair","ramp","grab_bar"))==0]
    sample=random.Random(seed).sample(empty,50); manifest=[]
    with zipfile.ZipFile(a.archive) as z:
        for r in sample:
            raw=z.read(r["image"]);assert hashlib.sha256(raw).hexdigest()==r["sha256"]
            name=Path(r["image"]).name;(photos/name).write_bytes(raw)
            manifest.append(dict(filename=name,split=split[r["image"]],sha256=r["sha256"]))
    write(a.out/"sample_manifest.csv",manifest)
    tiny=[dict(image=r["image"],split=split[r["image"]],width=r["width"],height=r["height"]) for r in data if min(int(r["width"]),int(r["height"]))<320]
    write(a.out/"tiny_images.csv",tiny)
    out=dict(seed=seed,adjacent=describe(observed),random=describe(control),null_mean=float(null.mean()),permutations=len(null),two_sided_p=float(pval),empty_by_split=dict(Counter(split[r["image"]] for r in empty)),sample_by_split=dict(Counter(r["split"] for r in manifest)),tiny_short_side_under_320=dict(Counter(r["split"] for r in tiny)))
    print(json.dumps(out,indent=2));(a.out/"summary.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":main()
