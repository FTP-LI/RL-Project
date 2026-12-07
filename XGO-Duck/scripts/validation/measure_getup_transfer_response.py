"""Read the command and posture that followed the actual policy handoff."""
import csv
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT, checked, write_rows


def main(key="getup_upright_transfer"):
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][key]
    file=checked(ROOT/node["collection"],node["collection_sha256"])
    meta=json.loads(file.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    report=ROOT/"records/reports"/key.replace("_","-")
    roles=cfg["standing_pair"]["roles"][1:]
    rows=json.loads(checked(file.parent/"standing-transfer.json", meta["standing_transfer_sha256"]).read_bytes())
    rows=[r for r in rows if r.get("role",roles[-1])==roles[-1]]
    names=cfg["walking"]["joint_names"]
    events={(r["world"],r["control"]):r for r in rows}
    with (report/"two-scene-stability.csv").open() as f:
        states={(r["role"],int(r["world"]),int(r["state"])):r for r in csv.DictReader(f)}
    adjustments=json.loads(checked(file.parent/"settled-leg-adjustment.json",meta["adjustment_sha256"]).read_bytes())
    loads={(r["role"],r["world"],r["control"]):r["foot_load_bw"] for r in adjustments}
    # Loads describe the current control sample; the k+1 posture follows its command.
    angles={}
    addresses=meta["qpos_joint_addresses"]
    first_needed=min((r["first"] for r in rows),default=400)-5
    for role in roles:
        for part in meta["branches"][role]["chunks"]:
            lo,hi=max(first_needed,part["first"]),min(550,part["last"])
            if lo>hi:continue
            with np.load(checked(file.parent/role/part["file"],part["sha256"])) as z:
                q=z["qpos"][lo-part["first"]:hi-part["first"]+1,[223,428]][:,:,addresses]
                for j,world in enumerate((223,428)):
                    angles.update({(role,world,k):a for k,a in zip(range(lo,hi+1),q[:,j])})
    traces=[]
    for world in (223,428):
        seq=[r for r in rows if r["world"]==world]
        if not seq:
            continue
        first=seq[0]["first"]
        for k in range(first-5,min(first+50,549)+1):
            packet=events.get((world,k))
            if packet:
                gap=np.subtract(packet["standing_target"],packet["original_target"])
                i=int(np.argmax(abs(gap)))
                delivered=np.subtract(packet["actual"],packet["original_target"])
            for role in roles:
                s=states[role,world,k+1]
                left_load,right_load=loads[role,world,k]
                traces.append(dict(left_load_at_control_bw=left_load,right_load_at_control_bw=right_load,
                    monitored_joint=names[i] if packet else "",joint_angle_before_rad=angles[role,world,k][i] if packet else "",
                    joint_angle_after_rad=angles[role,world,k+1][i] if packet else "",world=world,role=role,control=k,effect_state=k+1,
                    command_ms=(k-first)*20,posture_ms=(k+1-first)*20,
                    height_mm=s["height_mm"],tilt_deg=s["tilt_deg"],speed_rad_s=s["angular_speed_rad_s"],
                    head=s["head"],left=s["left"],right=s["right"],stable=s["stable"],
                    blend_fraction=packet["alpha"] if packet and role==roles[-1] else 0,
                    largest_gap_joint=names[i] if packet and role==roles[-1] else "",
                    policy_minus_original_rad=gap[i] if packet and role==roles[-1] else "",
                    delivered_delta_same_joint_rad=delivered[i] if packet and role==roles[-1] else ""))
    if traces:
        write_rows(report/"transfer-response.csv",traces)
    print("response frames",len(traces),flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("stage",nargs="?",default="getup_upright_transfer")
    main(parser.parse_args().stage)
