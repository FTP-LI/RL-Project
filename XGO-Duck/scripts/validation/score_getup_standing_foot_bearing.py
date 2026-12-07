"""Independently rebuild all transfer targets, including unchanged controls, before scoring gains."""
import csv
import numpy as np

import test_getup_standing_foot_bearing as stage
from review_getup_terminal_tilt import main as score
from render_getup_self_contact_physical import Scene,configured
from standing_foot_bearing import StandingFootBearing


def main():
    score("score",stage)
    route=stage.route
    node=route.read(route.PROJECT)["goal_execution"][stage.KEY];root=route.ROOT
    src=root/node["collection"];col=route.read(src,node["collection_sha256"])
    cfg=route.read(root/node["protocol"],node["protocol_sha256"])
    joint=cfg["walking"]["joint_names"].index("right_hip_pitch")
    limits=np.asarray(cfg["environment"]["joint_limits"])
    events=route.read(src.parent/"standing-transfer.json",col["standing_transfer_sha256"])
    logged=route.read(src.parent/"bearing-feedback.json",col["bearing_feedback_sha256"])
    forecast={(r["role"],r["control"],r["world"]):r for r in logged}
    model=Scene(configured(cfg).scene,device="cpu").compile()
    changes=[];checked=0
    for role in stage.ROLES[1:]:
        sensor=StandingFootBearing(model)
        rows=[r for r in events if r["role"]==role]
        br=col["branches"][role];sub=src.parent/role
        file=sub/"pre-roll-standing.npz";assert route.sha(file)==br["standing_sha256"]
        with np.load(file) as z:delivered=z["actual_target"];obs=z["actor_input"][:,:,:6]
        ws=sorted({r["world"] for r in rows});qs={}
        for part in br["chunks"]:
            if part["last"]<min(r["control"] for r in rows) or part["first"]>550:continue
            path=sub/part["file"];assert route.sha(path)==part["sha256"]
            with np.load(path) as z:qs.update((int(k),q) for k,q in zip(z["control"],z["qpos"][:,ws]))
        for r in rows:
            w,k=r["world"],r["control"];q=qs[k][ws.index(w)]
            angle,reference,extra=sensor.read(w,k,r["first"],q)
            prev=np.asarray(r["previous"]);alpha=r["alpha"]
            def bounded(target):
                return prev+np.clip(np.clip(target,limits[:,0],limits[:,1])-prev,-.04,.04)
            nominal=bounded((1-alpha)*np.asarray(r["original_target"])+alpha*np.asarray(r["standing_target"]))
            x=obs[k-100,w]
            rate=(-x[5]*x[1]+x[4]*x[2])/max(np.hypot(x[4],x[5]),1e-6)
            allowed=not r["head"] and min(r["feet_bw"])>=cfg["upright_transfer"]["min_foot_bw"]
            if allowed:
                nominal[joint]-=np.sign(rate)*min(.04,.02*max(0.,abs(rate)-.30))
                nominal=bounded(nominal)
            desired=nominal.copy()
            if allowed and role==stage.ROLES[-1]:
                desired[joint]+=extra
            final=bounded(desired)
            actual=delivered[k-100,w]
            np.testing.assert_allclose(actual,final,rtol=0,atol=3e-5)
            checked+=1
            if role!=stage.ROLES[-1] or not allowed or extra==0:continue
            e=forecast[role,k,w]
            np.testing.assert_allclose([angle,reference,extra],[e["bearing_rad"],e["initial_rad"],e["requested_offset_rad"]],rtol=0,atol=3e-5)
            diff=actual[joint]-nominal[joint]
            changes.append(dict(world=w,control=k,bearing_rad=angle,initial_rad=reference,pitch_rad_s=rate,
                                requested_offset_rad=extra,target_change_rad=abs(diff),signed_right_hip_change_rad=diff))
    out=stage.REPORT
    with (out/"corrected-targets.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=changes[0]);wr.writeheader();wr.writerows(changes)
    d=route.read(out/"decision.json")
    changed={r["world"] for r in changes if r["target_change_rad"]>3e-5}
    gains=sorted(changed.intersection(d["new_over_accepted_and_both"]))
    report=dict(verified_transfer_packets=checked,changed_worlds=sorted(changed),verified_common_fixed_gains=gains,
        coverage=d["both_pose_coverage"],maintained=d["maintained_both_repeats"],
        eligible=len(gains)>=2 and d["both_pose_coverage"] and d["maintained_both_repeats"],
        learning_updates=0,independent_seed_used=False)
    route.write(out/"target-verdict.json",report);print(report,flush=True)


if __name__=="__main__":main()
