"""Recompute blend onset, motor delivery and fixed-case gains on the recorded state clock."""
import csv
import numpy as np
import test_getup_standing_early_blend as stage
from review_getup_terminal_tilt import main as score
from check_final_standing_components import main as verify_final


def main():
    score("score",stage)
    verify_final(stage.STAGE)
    route=stage.route
    node=route.read(route.PROJECT)["goal_execution"][stage.KEY]
    src=route.ROOT/node["collection"]
    meta=route.read(src,node["collection_sha256"])
    cfg=route.read(route.ROOT/node["protocol"],node["protocol_sha256"])
    gate=cfg["upright_transfer"]
    assert gate["tilt_deg"]==cfg["environment"]["criteria"]["tilt_max_deg"]==15
    assert gate["consecutive"]==1 and meta["late_control"]==365
    journal=route.read(src.parent/"settled-leg-adjustment.json",meta["adjustment_sha256"])
    packets=route.read(src.parent/"standing-transfer.json",meta["standing_transfer_sha256"])
    names=cfg["walking"]["joint_names"]
    hip=names.index("right_hip_pitch")
    limits=np.asarray(cfg["environment"]["joint_limits"])
    branch_rows=[]
    first_targets={}
    exposures=set()
    total=0
    roles=stage.ROLES[1:]
    for role in roles:
        records=[r for r in packets if r["role"]==role]
        worlds=sorted({r["world"] for r in records})
        folder=src.parent/role
        branch=meta["branches"][role]
        path=folder/"pre-roll-standing.npz"
        assert route.sha(path)==branch["standing_sha256"]
        with np.load(path) as z:
            motor=z["actual_target"]
            sensor=z["actor_input"][:,:,:6]
        state={}
        for part in branch["chunks"]:
            if part["last"]<365 or part["first"]>550:continue
            path=folder/part["file"]
            assert route.sha(path)==part["sha256"]
            with np.load(path) as z:
                state.update({int(k):(h,hd) for k,h,hd in zip(z["control"],z["height"],z["head_contact"])})
        if role==roles[0]:
            common=state[365]
        state[365]=common
        for w in worlds:
            events=[r for r in records if r["world"]==w]
            start=events[0]["control"]
            eligibility=[]
            for r in journal:
                if r["role"]!=role or r["world"]!=w or r["path_control"]<400 or r["control"]>start:
                    continue
                k=r["control"]
                x=sensor[k-100,w]
                tilt=float(np.degrees(np.arccos(np.clip(-x[5]/np.linalg.norm(x[3:6]),-1,1))))
                height,head=state[k]
                if (not head[w] and min(r["foot_load_bw"])>=gate["min_foot_bw"]
                    and height[w]>=gate["min_height_m"] and np.linalg.norm(x[:3])<=gate["speed_rad_s"]):
                    eligibility.append((k,tilt))
            threshold=gate["candidate_start_deg"] if role==roles[-1] else gate["tilt_deg"]
            k,tilt=next(pair for pair in eligibility if pair[1]<=threshold)
            assert (k,start)==(start,events[0]["first"])
            for r in events:
                k=r["control"]
                prev=np.asarray(r["previous"])
                blend=min(1.,(k-start+1)/gate["blend_controls"])
                assert abs(r["alpha"]-blend)<1e-6
                def clamp(q):
                    return prev+np.clip(np.clip(q,limits[:,0],limits[:,1])-prev,-.04,.04)
                original=np.asarray(r["original_target"])
                dest=clamp(original*(1-blend)+np.asarray(r["standing_target"])*blend)
                if not r["head"] and min(r["feet_bw"])>=gate["min_foot_bw"]:
                    x=sensor[k-100,w]
                    rate=(-x[5]*x[1]+x[4]*x[2])/max(1e-6,np.hypot(x[4],x[5]))
                    dest[hip]-=np.sign(rate)*min(.04,.02*max(0,abs(rate)-.30))
                    dest=clamp(dest)
                sent=motor[k-100,w]
                np.testing.assert_allclose(dest,sent,atol=3e-5,rtol=0)
                total+=1
                if k==start:
                    delta=sent-original
                    peak=int(np.argmax(abs(delta)))
                    if role==roles[-1] and tilt>gate["tilt_deg"] and abs(delta[peak])>3e-5:
                        exposures.add(w)
                    first_targets[role,w]=start
                    branch_rows.append(dict(role=role,world=w,start=k,tilt_deg=tilt,
                        joint=names[peak],before_rad=original[peak],delivered_rad=sent[peak],
                        difference_rad=delta[peak],head_bw_next=next(e["head_bw"] for e in journal if e["role"]==role and e["world"]==w and e["control"]==k+1)))
    with (stage.REPORT/"first-packet.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=branch_rows[0])
        writer.writeheader()
        writer.writerows(branch_rows)
    result=route.read(stage.REPORT/"decision.json")
    earlier={w for w in exposures if all(first_targets[roles[-1],w]<first_targets[ctrl,w] for ctrl in roles[:2])}
    gains=sorted(earlier.intersection(result["new_over_accepted_and_both"]))
    report=dict(verified_packets=total,changed_on_entry=sorted(exposures),earlier_than_both=sorted(earlier),
                verified_common_fixed_gains=gains,coverage=result["both_pose_coverage"],maintained=result["maintained_both_repeats"],
                eligible=len(gains)>=2 and result["both_pose_coverage"] and result["maintained_both_repeats"],
                learning_updates=0,independent_seed_used=False)
    route.write(stage.REPORT/"target-verdict.json",report)
    print(report,flush=True)

if __name__=="__main__":main()
