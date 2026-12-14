"""Prepare frozen Phase 0 data, compare validation budgets, or unseal the final test once."""
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
EV = HERE.parent / "phase0/evidence"
SEED = 1729
SELECTED = "size_s_cap15"
SELECTED_SHA256 = "38090ccf823dc948119c367015b53235d21e0d4c08aa8ae1b8ee8251fadb82b3"
SPLIT = "1d7e3abd37099a0952373d32c9c8523d2833ece3a0f70e5aefcaa3e655c72258"
BASE = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
CLASSES = ["step","stair","ramp","grab_bar"]
STAGES=("small","train","small_steps","size_s","cap15","size_s_cap15")
BASE_S="1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a"
CONFIG = dict(nbs=4,epochs=30,imgsz=960,batch=4,optimizer="AdamW",lr0=.001,lrf=.01,
              seed=SEED,deterministic=True,workers=2,amp=False,patience=0,
              save=True,save_period=5,plots=True,cache=False,device=0)
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024**2),b""):h.update(block)
    return h.hexdigest()
def read(name):
    with (EV/name).open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))
def save(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2),encoding="utf8");tmp.replace(path)
def verify_split():
    if sha(EV/"frozen_split.csv")!=SPLIT:raise ValueError("Frozen split checksum mismatch")
def prepare(source,root):
    verify_split()
    if not source:raise ValueError("Specify --source as the archive or the folder containing images/.")
    final=root/"data"
    if final.exists():raise ValueError("Prepared data already exists. Use the existing copy or a fresh workspace.")
    tmp=root/"preparing";tmp.mkdir(exist_ok=True)
    boxes=defaultdict(list)
    for b in read("boxes.csv"):boxes[b["image"]].append(b)
    lists=defaultdict(list); tiny=defaultdict(int)
    with (zipfile.ZipFile(source) if source.is_file() else nullcontext(None)) as archive:
        for r in read("frozen_split.csv"):
            name=r["image"];split=r["split"]
            raw=archive.read(name) if archive else (source/name).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=r["sha256"]:raise ValueError(name)
            rel=Path("images")/split/Path(name).name
            dest=tmp/rel;dest.parent.mkdir(exist_ok=True,parents=True)
            with Image.open(io.BytesIO(raw)) as im:
                w,h=im.size
                # Raw CVAT coordinates: keep raster orientation; remove rotation metadata.
                # Small frames sit on a square canvas. Limit longest-side upscaling to 2x.
                side=max(480,w,h) if min(w,h)<320 else None
                dx=dy=0
                if side:
                    dx,dy=(side-w)//2,(side-h)//2
                    canvas=Image.new("RGB",(side,side),(114,114,114))
                    canvas.paste(im.convert("RGB"),(dx,dy));canvas.save(dest,quality=95)
                    w=h=side;tiny[split]+=1
                elif im.getexif().get(274,1)!=1:im.convert("RGB").save(dest,quality=95)
                else:dest.write_bytes(raw)
            lines=[]
            for b in boxes[name]:
                x,y,X,Y=(float(b[k]) for k in ("xtl","ytl","xbr","ybr"))
                lines.append(f"{CLASSES.index(b['kind'])} {(x+X+2*dx)/(2*w):.9f} {(y+Y+2*dy)/(2*h):.9f} {(X-x)/w:.9f} {(Y-y)/h:.9f}")
            label=tmp/"labels"/split/(dest.stem+".txt");label.parent.mkdir(exist_ok=True,parents=True)
            label.write_text("\n".join(lines));lists[split].append(rel.as_posix())
    lists["small"]=sorted(random.Random(SEED).sample(sorted(lists["train"]),round(.1*len(lists["train"]))))
    for key,paths in lists.items():
        (tmp/(key+".txt")).write_text("".join("./"+path+"\n" for path in paths))
    for key in ("small","train","final"):
        spec=dict(path=str(final),train="small.txt" if key=="small" else "train.txt",val="val.txt",names=CLASSES)
        if key=="final":spec["test"]="test.txt"
        (tmp/(key+".yaml")).write_text(yaml.safe_dump(spec))
    result=dict(frozen_sha256=SPLIT,seed=SEED,images={k:len(v) for k,v in lists.items()},tiny_padded=dict(tiny),size=960)
    save(tmp/"prepared.json",result);tmp.rename(final);print(json.dumps(result,indent=2))
def make_lists(root, *, combo_only=False):
    data=root/"data"
    def paths(tag):return (data/(tag+".txt")).read_text().splitlines()
    train, val, small=map(paths,("train","val","small"))
    if not set(small)<set(train) or set(train)&set(val):raise ValueError("Partition mismatch")
    positive={Path(b["image"]).name for b in read("boxes.csv")}
    with_boxes=[f for f in train if Path(f).name in positive]
    empty=[f for f in train if Path(f).name not in positive]
    cap=sorted(with_boxes+random.Random(SEED).sample(empty,len(with_boxes)*15//85))
    cycles,extra=divmod(len(train),len(small))
    repeated=small*cycles+random.Random(SEED).sample(small,extra)
    rng=random.Random(SEED)
    smoke=rng.sample(train,8)
    smoke_val=rng.sample(val,8)
    plans=dict(train=train,small=small,small_steps=repeated,size_s=train,cap15=cap,smoke=smoke)
    if combo_only:
        plans = {"cap15": cap}
    else:
        (data/"smoke_val.txt").write_text("".join(x+"\n" for x in smoke_val))
    stats={}
    for key,items in plans.items():
        file=data/(key+".txt")
        spec=dict(path=str(data),train=file.name,val="smoke_val.txt" if key=="smoke" else "val.txt",names=CLASSES)
        manifests = {data/(key+".yaml"): yaml.safe_dump(spec)}
        if key not in ("train","small"):
            manifests[file] = "".join(x+"\n" for x in items)
        for path, content in manifests.items():
            if combo_only and path.exists():
                if path.read_text() != content:
                    raise ValueError(f"Existing cap15 manifest differs: {path}")
            else:
                path.write_bytes(content.encode("utf8"))
        stats[key]=dict(unique=len(set(items)),draws=len(items),empty_draws=sum(Path(x).name not in positive for x in items),
                        planned_updates=((len(items)+3)//4)*(1 if key=="smoke" else CONFIG["epochs"]))
    if combo_only:
        return {"size_s_cap15": stats["cap15"]}
    save(root/"budgets.json",stats)
    return stats

def measure(model,root,split,tag,device):
    data=root/"data"/("final.yaml" if split=="test" else ("smoke.yaml" if tag=="smoke" else "train.yaml"))
    counts = {}
    if split == "test":
        def record_images(validator):
            counts["images"] = int(validator.seen)
        model.add_callback("on_val_end", record_images)
    metrics=model.val(data=str(data),split=split,device=device,imgsz=960,batch=4,workers=0 if device=="cpu" else 2,
                      conf=.001,iou=.7,plots=True,project=str(root/"metrics"),name=tag,exist_ok=True)
    folder=Path(metrics.save_dir);box=metrics.box
    per={}
    for i,k in enumerate(box.ap_class_index):
        per[CLASSES[int(k)]]=dict(zip(("precision","recall","AP50","AP50_95"),map(float,box.class_result(i))))
    summary=dict(ramp_support=int(metrics.nt_per_class[2]),split=split,checkpoint_sha256=sha(Path(model.ckpt_path)),mAP50=float(box.map50),
                 mAP50_95=float(box.map),precision=float(box.mp),recall=float(box.mr),per_class=per)
    if split == "test":
        summary.update(images=counts["images"], conf=0.001, iou=0.7)
        if summary["images"] != 831 or set(per) != set(CLASSES):
            raise RuntimeError("Incomplete held-out evaluation")
        if not list(folder.glob("*PR_curve.png")) or not (folder/"confusion_matrix.png").is_file():
            raise RuntimeError("Missing held-out evaluation plots")
    import numpy as np
    np.savetxt(folder/"confusion_matrix.csv",metrics.confusion_matrix.matrix,delimiter=",",fmt="%.0f")
    # Export the actual class-wise precision-recall curves used by the library.
    with (folder/"pr_points.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["class","confidence","recall","precision"])
        for i,k in enumerate(box.ap_class_index):
            writer.writerows((CLASSES[int(k)],float(t),float(r),float(p)) for t,r,p in zip(box.px,box.r_curve[i],box.p_curve[i]))
    save(folder/"metrics.json",summary)
    print(json.dumps(summary,indent=2));return summary
def best_tag(stage):
    return "size_s_cap15_best" if stage == "size_s_cap15" else stage

def run(a,root):
    import torch,ultralytics
    from ultralytics import YOLO
    verify_split()
    if ultralytics.__version__!="8.3.235":raise ValueError("Install ultralytics==8.3.235")
    device=0 if torch.cuda.is_available() else "cpu"
    if device=="cpu":torch.set_num_threads(4)
    if device=="cpu" and a.stage!="smoke":raise RuntimeError("Enable a Kaggle GPU before running.")
    if json.loads((root/"data/prepared.json").read_text())["frozen_sha256"]!=SPLIT:raise ValueError("Data mismatch")
    lock=root/"test-started.json"
    if lock.exists():raise RuntimeError("Test already opened. Inspect the saved logs; rerun disabled.")
    if a.stage!="smoke" and not (root/"smoke-passed.json").exists():
        raise RuntimeError("Run smoke first.")
    if a.stage=="test":
        if a.chosen != SELECTED or not a.confirm_validation:raise ValueError("Confirm the locked size_s_cap15 selection")
        if (root/"metrics/final").exists():raise RuntimeError("Prior final evaluation artifacts present")
        data = root/"data"
        spec = yaml.safe_load((data/"final.yaml").read_text())
        if Path(spec["path"]).resolve() != data.resolve() or spec["test"] != "test.txt" or spec["names"] != CLASSES:
            raise ValueError("Final dataset configuration mismatch")
        frozen = {"./images/test/" + Path(r["image"]).name for r in read("frozen_split.csv") if r["split"] == "test"}
        manifest = (data/"test.txt").read_text().splitlines()
        if len(manifest) != 831 or len(frozen) != 831 or set(manifest) != frozen:
            raise ValueError("Expected the 831 frozen held-out images")
        if any(not (data/name).is_file() for name in manifest):
            raise ValueError("Held-out image missing")
        expected={}
        for tag in STAGES:
            if tag == "small_steps":continue
            if not (root/(tag+"-verified.json")).exists():raise ValueError("Validation or endpoint evaluation incomplete: "+tag)
            report=json.loads((root/"metrics"/best_tag(tag)/"metrics.json").read_text())
            weight=root/"fits"/tag/"weights/best.pt"
            marker=json.loads((root/(tag+"-verified.json")).read_text())
            if report["split"] != "val" or not (marker["best_sha256"] == report["checkpoint_sha256"] == sha(weight)):
                raise ValueError("Validation checkpoint mismatch: "+tag)
            expected[tag]=report["checkpoint_sha256"]
        if expected[SELECTED] != SELECTED_SHA256:raise ValueError("Selected checkpoint differs from the locked SHA-256")
        model=YOLO(str(root/"fits"/SELECTED/"weights/best.pt"))
        with lock.open("x") as f:json.dump(dict(frozen_split=SPLIT,checkpoints=expected,chosen=SELECTED,small_steps="skipped by decision"),f)
        measure(model,root,"test","final",device);return
    budgets=make_lists(root, combo_only=a.stage=="size_s_cap15")
    tag=a.stage; folder=root/"fits"/tag; weights=folder/"weights"
    report=root/"metrics"/best_tag(tag)/"metrics.json"
    if (root/(tag+"-verified.json")).exists():raise ValueError("Experiment already evaluated.")
    dataset = "cap15" if tag == "size_s_cap15" else tag
    config=dict(**CONFIG,data=str(root/"data"/(dataset+".yaml")),project=str(root/"fits"),name=tag,exist_ok=True)
    if tag=="smoke":config.update(epochs=1,device=device,workers=0,close_mosaic=0)
    initial=HERE/("yolov8s.pt" if tag in ("size_s","size_s_cap15") else "yolov8n.pt")
    expected_base=BASE_S if tag in ("size_s","size_s_cap15") else BASE
    contract=dict(config=config,split=SPLIT,initial_sha256=expected_base,train_list_sha256=sha(root/"data"/(dataset+".txt")))
    contract_path=root/(tag+"-config.json")
    if contract_path.exists() and json.loads(contract_path.read_text())!=contract:raise ValueError("Run configuration changed.")
    save(contract_path,contract)
    if not (root/"environment.txt").exists():
        (root/"environment.txt").write_text(platform.platform()+"\n"+(torch.cuda.get_device_name() if device==0 else "CPU")+"\n"+
            subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True))
    done=root/(tag+"-fit-complete.json")
    if not done.exists():
        if a.resume:
            if not a.resume.is_file():raise ValueError("Missing resume checkpoint")
            if a.resume.resolve().parent!=weights.resolve():raise ValueError("Restore the matching run directory first")
            trainer=YOLO(str(a.resume)); options=dict(resume=True)
        else:
            if (weights/"last.pt").exists():raise ValueError("Existing fit: use --resume")
            if sha(initial)!=expected_base:raise ValueError("Pretrained weight hash mismatch")
            trainer=YOLO(str(initial)); options=config
        started=time.monotonic()
        def pause_after_checkpoint(t):
            count=int(max(state["step"].item() for state in t.optimizer.state.values() if "step" in state))
            planned=(t.epoch+1)*len(t.train_loader)
            if count!=planned:raise RuntimeError(f"AdamW counter {count} differs from expected {planned}")
            save(folder/"progress.json",dict(epochs=t.epoch+1,optimizer_steps=count))
            print("Completed optimizer updates",count,flush=True)
            if a.minutes and t.epoch+1<t.epochs and time.monotonic()-started>=60*a.minutes:
                print("Session budget reached. Last epoch checkpoint saved; export state and resume.",flush=True)
                raise SystemExit(0)
        trainer.add_callback("on_model_save",pause_after_checkpoint)
        trainer.train(**options)
        progress=json.loads((folder/"progress.json").read_text())
        if progress["optimizer_steps"]!=budgets[tag]["planned_updates"]:raise RuntimeError("Budget incomplete")
        save(done,dict(best_sha256=sha(weights/"best.pt"),**progress))
    if sha(weights/"best.pt")!=json.loads(done.read_text())["best_sha256"]:raise ValueError("Best checkpoint changed")
    measure(YOLO(str(weights/"best.pt")),root,"val",best_tag(tag),device)
    if tag=="smoke":
        if not list(report.parent.glob("*PR_curve.png")) or not (report.parent/"confusion_matrix.png").exists():
            raise RuntimeError("Missing smoke evaluation plots")
        save(root/"smoke-passed.json",dict(split=SPLIT,device=device,best=sha(weights/"best.pt")))
    else:
        measure(YOLO(str(weights/"last.pt")),root,"val",tag+"_endpoint",device)
    save(root/(tag+"-verified.json"),json.loads(done.read_text()))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","smoke",*STAGES,"test"])
    p.add_argument("--root",type=Path,default=Path("/kaggle/working/accesspath-run"))
    p.add_argument("--source",type=Path);p.add_argument("--resume",type=Path)
    p.add_argument("--minutes",type=int,default=0,help="Pause after a saved epoch when this session budget is reached.")
    p.add_argument("--chosen",choices=STAGES);p.add_argument("--confirm-validation",action="store_true")
    a=p.parse_args();root=a.root.resolve();root.mkdir(parents=True,exist_ok=True)
    if a.stage=="prepare":prepare(a.source,root)
    else:run(a,root)
