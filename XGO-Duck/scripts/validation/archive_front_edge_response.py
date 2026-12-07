"""Read the observed hip angles, actual commands and contact loads in the causal forks."""
import csv,json
from pathlib import Path
import numpy as np
from review_nominal_skill_composition_handoff import read,sha

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/getup-front-edge-hip-training"

def main():
    records=[];packets=[]
    for seed,w in ((1262,47),(1263,174)):
        folder=OUT/f"seed-{seed}-world-{w}";receipt=read(folder/"receipt.json");k0=receipt["fork_control"]
        node=read(ROOT/"project.json")["goal_execution"][f"nominal_low_friction_roll_multi_entry_bank_s{seed}"]
        source=read(ROOT/node["collection"],receipt["source"])
        cfg_node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
        cfg=read(ROOT/cfg_node["protocol"],receipt["protocol"])
        with np.load(folder/"front-hip.npz") as z:
            changes=z["changes"];chosen=int(changes[0,1]);candidate=z["targets"]
        addr=source["qpos_joint_addresses"][chosen]
        for k,j,gap,jac,asked,delta in changes:
            j=int(j);idx=int(k)-k0
            sent=float(candidate[idx,j]);lo,hi=cfg["environment"]["joint_limits"][j]
            before=sent-delta
            clipped=abs(delta)<abs(asked)-1e-5
            packets.append(dict(seed=seed,world=w,control=int(k),joint=cfg["walking"]["joint_names"][j],
                edge_gap_mm=gap*1000,original_requested_target_rad=before,requested_offset_rad=asked,
                delivered_target_rad=sent,delivered_offset_rad=delta,rate_limited=int(clipped and lo<before+asked<hi)))
        for role in ("original-a","original-b","front-hip"):
            with np.load(folder/(role+".npz")) as z:
                a=z["measurements"];q=z["qpos"];dest=z["targets"]
                for i in range(min(len(a),125)):
                    records.append(dict(seed=seed,world=w,role=role,ms=(i+1)*4,left_hip_target_rad=dest[i//5,chosen],
                        left_hip_measured_rad=q[i,addr],head_bw=a[i,2],left_bw=a[i,3],right_bw=a[i,4],tilt_deg=a[i,-1]))
    for name,rows in (("changes.csv",packets),("first-500ms.csv",records)):
        with (OUT/name).open("w",newline="") as f:
            out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    print("Verified",len(packets),"trigger packets and",len(records),"physical samples")
if __name__=="__main__":main()
