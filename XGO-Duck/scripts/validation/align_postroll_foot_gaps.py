"""Describe the longest measured flight after feet have taken contact back from the head."""
import csv
import json

import numpy as np
from score_roll_midturn_forces import ROOT,STAGE


def leg_gap(load):
    head=load[:,1]>.01
    feet=load[:,2:];ground=load[:,0]>.01
    starts=np.flatnonzero(~ground[1:] & ground[:-1])+1
    traversed=np.maximum.accumulate(head)
    choices=[]
    for start in starts:
        if start<10 or not traversed[start] or head[start-10:start].any():
            continue
        if not (feet[start-10:start].sum(axis=1)>.01).all():
            continue
        end=start
        while end<len(ground) and not ground[end]:end+=1
        if end==len(ground) or feet[end].sum()<=.01 or head[end]:
            continue
        choices.append((end-start,start,end))
    return max(choices,key=lambda item:item[0],default=None)


def main():
    root=ROOT/"records/evaluations"/STAGE/"selected-repeat"
    out=ROOT/"records/reports"/STAGE
    rows=[]
    for arm in ("original-a","original-b"):
        d=root/arm
        result=json.loads((d/"result.json").read_bytes())
        with np.load(d/"solver-window.npz") as z:
            t,load,vz=z["elapsed_ms"],z["normal_bw"],z["root_vz_m_s"]
        for w in result["entered"]:
            gap=leg_gap(load[:,w])
            row=dict(arm=arm,world=w,admitted=int(w in result["admitted"]),gap_ms=0,
                     start_ms="",loaded_again_ms="",vz_before_m_s="",vz_after_m_s="",
                     preceding_10ms_mean_bw="",last_loaded_foot="")
            if gap:
                duration,start,end=gap
                feet=load[start-1,w,2:]>.01
                row.update(gap_ms=duration,start_ms=t[start],loaded_again_ms=t[end],
                           vz_before_m_s=vz[start-1,w],vz_after_m_s=vz[end,w],
                           preceding_10ms_mean_bw=float(load[start-10:start,w,0].mean()),
                           last_loaded_foot="both" if feet.all() else ("left" if feet[0] else "right" if feet[1] else "below-threshold"))
            rows.append(row)
    with (out/"post-foot-gaps.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    for arm in ("original-a","original-b"):
        for adm in (0,1):
            group=[r for r in rows if r["arm"]==arm and r["admitted"]==adm]
            exposed=[r for r in group if r["gap_ms"]]
            print(arm,adm,len(group),len(exposed),[(k,round(float(np.median([r[k] for r in exposed])),4)) for k in
                  ("gap_ms","start_ms","vz_before_m_s","preceding_10ms_mean_bw")])
    pairs=list(zip(rows[:len(rows)//2],rows[len(rows)//2:]))
    assert all(a["world"]==b["world"] for a,b in pairs)
    cross=[(a,b) if not a["admitted"] else (b,a) for a,b in pairs if a["admitted"]!=b["admitted"]]
    both=[(a,b) for a,b in cross if a["gap_ms"] and b["gap_ms"]]
    print("paired discordant cases",len(cross),"both with a gap",len(both))
    for key in ("gap_ms","vz_before_m_s","preceding_10ms_mean_bw"):
        diffs=[a[key]-b[key] for a,b in both]
        print(key,"miss larger",sum(v>0 for v in diffs),"ties",sum(v==0 for v in diffs),"median",np.median(diffs))


if __name__=="__main__":
    main()
