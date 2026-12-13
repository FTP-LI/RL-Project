"""Verify constant joint targets in the local six preserved training entries before scoring opportunities."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from review_native_stand_transfer import ROOT,OUT,CASES


def main():
    rows=[]
    for seed,w in CASES:
        sub=OUT/f"seed-{seed}-world-{w}"
        receipt=json.loads((sub/"receipt.json").read_bytes())
        rec=receipt["entry"]
        key=rec["binding"]
        assert key["seed"]==seed and key["world"]==w
        folder=Path.home()/"XGO-Duck/front-edge-native-entries"/f'{seed}-{w}-{key["source"][:10]}-{key["protocol"][:10]}'
        assert json.loads((folder/"entry.json").read_bytes())==rec
        path=folder/"entry.pt.gz"
        with path.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==rec["sha256"]
        with gzip.open(path,"rb") as f:
            archived=torch.load(f,weights_only=False,map_location="cpu")
        assert archived["controller_hash"]==rec["controller"]
        nominal=archived["controller"]["path"][347-175:375-175]
        assert nominal.shape==(28,14)
        delta=np.max(np.abs(nominal-nominal[-1]))
        with np.load(sub/"transfer.npz") as z:
            speed=np.max(abs(z["actual_speed"]),axis=1)
            feet=z["loads"][:,1:3]
            k=z["control"]
            clock=z["clock"]
            matches=np.flatnonzero((clock>=352)&(clock<375)&(speed<=.1)&(feet.min(axis=1)>=.1)&(delta<1e-7))
            row=dict(seed=seed,world=w,peak_nominal_variation_rad=delta,recorded_blend=receipt["standing_control"],
                     eligible_step="",path_step="",skip_ms=0,peak_speed_rad_s="",left_bw="",right_bw="")
            if len(matches):
                i=matches[0]
                row.update(eligible_step=k[i],path_step=clock[i],skip_ms=int(375-clock[i])*20,peak_speed_rad_s=speed[i],
                           left_bw=feet[i,0],right_bw=feet[i,1])
            rows.append(row)
            print(seed,w,delta,row["eligible_step"],row["skip_ms"])
    with (ROOT/"records/reports/getup-second-dwell/training-screen.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

if __name__=="__main__":main()
