"""Measure the opportunity for a two-step knee gap rule on archived, untouched training inputs."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from review_native_stand_transfer import CASES,OUT,ROOT

def main():
    rows=[]
    with (OUT/"outcomes.csv").open() as f:
        labels={(int(row["seed"]),int(row["world"])):row for row in csv.DictReader(f)}
    for seed,w in CASES:
        d=OUT/f"seed-{seed}-world-{w}"
        rec=json.loads((d/"receipt.json").read_bytes())
        capture=json.loads((ROOT/"records/reports/getup-knee-capacity-training"/d.name/"entry.json").read_bytes())
        assert rec["entry"]==capture["entry_proof"]
        f=d/"transfer.npz"
        with np.load(f) as z:
            knees=[list(z["joints"]).index(s+"_knee") for s in ("left","right")]
            full=np.flatnonzero(z["alpha"]==1)
            k=z["control"][full]
            assert k[0]==rec["standing_control"]+24 and np.all(np.diff(k)==1)
            gap=abs(z["actor_destination"][full][:,knees]-z["delivered"][full][:,knees])
            q=z["qpos"][:,3:7].astype(float)
            q/=np.linalg.norm(q,axis=1)[:,None]
            a=z["measurements"]
        rate=np.r_[np.inf,2*np.arccos(np.clip(abs((q[1:]*q[:-1]).sum(1)),0,1))/.004]
        good=(a[:,3]<=.01)&(a[:,4:6].min(1)>=.10)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)&(rate<=1)
        ending=4*(len(good)-1-np.flatnonzero(~good)[-1])
        assert ending==int(labels[seed,w]["ending_slow_ms"])
        growth=np.diff(gap,axis=0)>.04
        hits=np.flatnonzero(np.any(growth[:-1]&growth[1:],axis=1))+3
        times=k[hits[hits<len(k)]]
        rows.append(dict(seed=seed,world=w,start=int(k[0]-24),first_possible=int(k[0]+3),
                         first_trigger=int(times[0]) if len(times) else "",trigger_by_400=int(np.any(times<=400)),
                         ending_slow_ms=ending,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        print(seed,w,k[0]+3,times[:1],ending)
    report=OUT.parent/"getup-standing-knee-history"
    with (report/"training-screen.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

if __name__=="__main__":main()
