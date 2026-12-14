"""Export convenient image lists from the immutable canonical split."""
import csv
import hashlib
import json
import sys
from pathlib import Path

def export(out):
    path=out/"frozen_split.csv"
    expected=json.loads((out/"summary.json").read_text())["split_sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("Split manifest differs from the Phase 0 freeze.")
    with path.open(encoding="utf8", newline="") as f:rows=list(csv.DictReader(f))
    for split in ("train","val","test"):
        names=[r["image"] for r in rows if r["split"]==split]
        (out/(split+".txt")).write_bytes(("\n".join(names)+"\n").encode())
        print(split,len(names))
if __name__=="__main__":export(Path(sys.argv[1]))
