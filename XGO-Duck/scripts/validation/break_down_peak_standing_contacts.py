"""Break down the strongest foot impulse in each matched 100 ms window."""
import csv
from collections import defaultdict
import numpy as np
from compare_standing_yaw_impulses import OUT, read, save


def main():
    groups=defaultdict(list)
    for r in read("loaded-contact-centres.csv"):
        groups[r["role"],int(r["world"]),int(r["control"]),r["foot"]].append(r)
    paired=read("matched-before-miss.csv")
    cases=sorted({(r["role"],int(r["reference"]),int(r["peer"])) for r in paired})
    result=[]
    for role,w,peer in cases:
        seq=[r for r in paired if r["role"]==role and int(r["reference"])==w and int(r["peer"])==peer]
        for side in ("left","right"):
            peak=max(seq,key=lambda r:abs(float(r[side+"_impulse_nms"])))
            k=int(peak["control"]);samples=groups[role,peer,k,side]
            if not samples:continue
            a=np.array([[float(r[s]) for s in ("dx_m","dy_m","fx_n","fy_n","yaw_nm","fz_n")] for r in samples])
            arm=a[:,0]*a[:,3]-a[:,1]*a[:,2]
            result.append(dict(role=role,reference=w,world=peer,foot=side,control=k,relative_ms=peak["relative_ms"],
                impulse_mNms=1000*float(peak[side+"_impulse_nms"]),loaded_substeps=len(samples),
                mean_dx_mm=1000*a[:,0].mean(),mean_dy_mm=1000*a[:,1].mean(),mean_fx_n=a[:,2].mean(),
                mean_fy_n=a[:,3].mean(),mean_fz_n=a[:,5].mean(),mean_arm_torque_mNm=1000*arm.mean(),
                mean_remaining_torque_mNm=1000*(a[:,4]-arm).mean(),mean_total_torque_mNm=1000*a[:,4].mean()))
    save("peak-foot-contacts.csv",result)
    for r in result:
        if r["role"]=="first-support-a" and r["world"]==r["reference"]:
            print(r["reference"],r["foot"],r["relative_ms"],round(r["impulse_mNms"],3))


if __name__=="__main__":main()
