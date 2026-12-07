"""Measure remaining time to head support once forward toe crossing can first inform a control."""
import csv
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BANK=ROOT/"records/reports/getup-portable-entry-bank"
OUT=ROOT/"records/reports/getup-first-supported-handoff"


def main():
    with (ROOT/"records/reports/reference-step-020/events.csv").open() as f:
        reference=list(csv.DictReader(f))
    latency=min(int(r["lift"])*20 for r in reference if r["lift"])
    rows=[]
    with (OUT/"training-support-edge.csv").open() as f:
        for event in csv.DictReader(f):
            seed,world=event["seed"],event["world"]
            with np.load(BANK/f"seed-{seed}"/f"world-{world}.npz") as z:
                a=z["measurements"]
            row=dict(seed=seed,world=world,ending_ms=event["terminal_slow_ms"],actionable_control="",
                     ms_to_persistent_head_load="",head_load_observed="",window_observed_ms="")
            edge=event["first_two_forward_outside_control"]
            if edge:
                ok=(a[:,0]>=300)&(a[:,3]<=.01)&(a[:,4:6].min(1)>=.10)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)
                start=int(np.flatnonzero(np.convolve(ok.astype(int),np.ones(5,int),"valid")==5)[0])+4
                indices=np.arange(start,min(start+251,len(a)),5)
                first=indices[a[indices,0]==int(edge)]
                assert len(first)==1
                confirmed=first[0]+5
                k=int(a[confirmed,0])+1
                ix=int(np.flatnonzero(a[:,0]==k)[0])
                head=a[ix:,3]>.01
                on=np.flatnonzero(np.convolve(head.astype(int),np.ones(5,int),"valid")==5)
                row.update(actionable_control=k,ms_to_persistent_head_load=4*(int(on[0])+1) if len(on) else "",
                           head_load_observed=int(bool(len(on))),window_observed_ms=4*len(head))
            rows.append(row)
    with (OUT/"step-time-after-front-edge.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    times=[r["ms_to_persistent_head_load"] for r in rows if r["ms_to_persistent_head_load"]!=""]
    print(len(times),"measured intervals;",sum(t>=latency for t in times),"at least",latency,"ms")


if __name__=="__main__":main()
