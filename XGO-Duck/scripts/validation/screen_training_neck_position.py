"""Check whether a flexed neck at first confirmed support also appears in the successful training recoveries."""
import csv
import numpy as np
from screen_training_support_edge import BANK, ROOT, OUT, read, geometry


def main():
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    addr=model.jnt_qposadr[model.joint("robot/neck_pitch").id]
    rows=[]
    with (BANK/"coverage.csv").open() as f:
        for r in csv.DictReader(f):
            seed,w=r["seed"],r["world"]
            with np.load(BANK/f"seed-{seed}"/f"world-{w}.npz") as z:a=z["measurements"];q=z["qpos"]
            eligible=(a[:,0]>=300)&(a[:,3]<=.01)&(a[:,4:6].min(1)>=.10)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)
            anchors=np.flatnonzero(np.convolve(eligible.astype(int),np.ones(5,int),"valid")==5)+4
            row=dict(seed=seed,world=w,ending_ms=int(r["slow_support_ms"]),first_control="",neck_angle_rad="",neck_velocity_rad_s="")
            if len(anchors):
                i=anchors[0];row.update(first_control=int(a[i,0]),neck_angle_rad=float(q[i,addr]),neck_velocity_rad_s=float((q[i,addr]-q[i-1,addr])/.004))
            rows.append(row)
    with (OUT/"first-support-neck-position.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for keep in (True,False):
        angles=[r["neck_angle_rad"] for r in rows if (r["ending_ms"]>=500)==keep and r["neck_angle_rad"]!=""]
        print(keep,len(angles),min(angles),np.median(angles),max(angles))


if __name__=="__main__":main()
