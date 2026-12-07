"""Compare same-duration yaw impulses with both successful standing peers."""
import csv
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parents[2]/"records/reports/getup-standing-yaw-wrench"
def read(name):
    with (OUT/name).open() as stream:return list(csv.DictReader(stream))
def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def main():
    pairs=read("matched-before-miss.csv");balance=read("momentum-balance.csv")
    components=("left","right","head","other")
    blocks=[];contrasts=[];frames=[]
    for role,w in sorted({(r["role"],int(r["reference"])) for r in pairs}):
        block=[r for r in pairs if r["role"]==role and int(r["reference"])==w]
        endpoints={}
        for peer in (w,404,428):
            rs=sorted([r for r in block if int(r["peer"])==peer],key=lambda r:int(r["relative_ms"]))
            if len(rs)!=5:continue
            assert list(map(lambda r:int(r["relative_ms"]),rs))==[-100,-80,-60,-40,-20]
            endpoints[peer]=rs
            row=dict(role=role,reference=w,world=peer,complete=int(rs[0]["complete"]),first_control=rs[0]["control"],last_control=rs[-1]["control"],
                     body_yaw_at_end=float(rs[-1]["body_yaw_end_rad_s"]))
            for g in components:row[g+"_mNms"]=1000*sum(float(r[g+"_impulse_nms"]) for r in rs)
            row["total_mNms"]=sum(row[g+"_mNms"] for g in components)
            blocks.append(row)
        if len(endpoints)!=3:continue
        sign=np.sign(float(endpoints[w][-1]["body_yaw_end_rad_s"]))
        for peer in (404,428):
            for first,last in zip(endpoints[w],endpoints[peer]):
                r=dict(role=role,reference=w,peer=peer,peer_pass=int(last["complete"]),relative_ms=int(first["relative_ms"]),yaw_sign=sign)
                for g in components:r[g+"_excess_mNms"]=sign*1000*(float(first[g+"_impulse_nms"])-float(last[g+"_impulse_nms"]))
                frames.append(r)
            sums={g:sum(r[g+"_excess_mNms"] for r in frames if r["role"]==role and r["reference"]==w and r["peer"]==peer) for g in components}
            contrasts.append(dict(role=role,reference=w,peer=peer,peer_pass=int(endpoints[peer][0]["complete"]),yaw_sign=sign,**sums))
    save("last-100ms.csv",blocks);save("paired-signed-excess.csv",contrasts);save("paired-20ms.csv",frames)
    aggregate=[]
    for w in (176,223,677):
        selected=[r for r in contrasts if r["role"] in ("first-support-a","first-support-b") and r["reference"]==w and r["peer_pass"]]
        if not selected:continue
        for g in components:
            vals=[r[g] for r in selected]
            aggregate.append(dict(world=w,contact_group=g,comparisons=len(vals),positive=sum(v>0 for v in vals),min_excess_mNms=min(vals),max_excess_mNms=max(vals)))
    save("two-repeat-foot-comparison.csv",aggregate)
    worst=max(float(r["absolute_residual_sum"])/max(float(r["absolute_ground_impulse_sum"]),1e-12) for r in balance)
    print("Largest absolute yaw impulse closure residual fraction",worst)
    for r in aggregate:
        if r["contact_group"] in ("left","right"):print(r)


if __name__=="__main__":main()
