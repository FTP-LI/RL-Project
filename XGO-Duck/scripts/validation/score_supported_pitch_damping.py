"""Require an actual actuator change before crediting any recovered fixed scene."""
import csv
import numpy as np
import test_getup_supported_pitch_damping as stage
from review_getup_terminal_tilt import main as score


def main():
    score("score",stage)
    route=stage.route
    node=route.read(route.PROJECT)["goal_execution"][stage.KEY]
    src=route.ROOT/node["collection"]
    col=route.read(src,node["collection_sha256"])
    events=route.read(src.parent/"pitch-damping.json",col["pitch_damping_sha256"])
    role=stage.ROLES[-1]
    file=src.parent/role/"pre-roll-standing.npz"
    assert route.sha(file)==col["branches"][role]["standing_sha256"]
    with np.load(file) as z:
        delivered=z["actual_target"]
    cfg=route.read(route.ROOT/node["protocol"],node["protocol_sha256"])
    joint=cfg["walking"]["joint_names"].index("right_hip_pitch")
    limit=np.asarray(cfg["environment"]["joint_limits"])[joint]
    transfers=route.read(src.parent/"standing-transfer.json",col["standing_transfer_sha256"])
    transfer={(t["control"],t["world"]):t for t in transfers if t["role"]==role}
    with np.load(file) as z:
        x=z["actor_input"]
        yz=x[:,:,4:6]
        pitch=(-yz[:,:,1]*x[:,:,1]+yz[:,:,0]*x[:,:,2])/np.maximum(np.linalg.norm(yz,axis=-1),1e-6)
    changes=[]
    for e in events:
        if not e["applied"]:
            continue
        assert e["role"]==role
        w,k=e["world"],e["control"]
        actual=delivered[k-100,w]
        np.testing.assert_allclose(actual,e["corrected_target"],rtol=0,atol=3e-5)
        nominal=np.asarray(e["usual_target"]);t=transfer[k,w]
        assert min(t["feet_bw"])>=cfg["upright_transfer"]["min_foot_bw"] and not t["head"]
        observed=float(pitch[k-100,w])
        np.testing.assert_allclose(observed,e["pitch_rad_s"],atol=1e-6)
        offset=-np.sign(observed)*min(.04,.02*max(0.,abs(observed)-.30))
        previous=t["previous"][joint]
        predicted=previous+np.clip(np.clip(nominal[joint]+offset,*limit)-previous,-.04,.04)
        np.testing.assert_allclose(predicted,actual[joint],rtol=0,atol=3e-5)
        np.testing.assert_allclose(np.delete(actual,joint),np.delete(nominal,joint),rtol=0,atol=3e-5)
        difference=abs(float(actual[joint]-nominal[joint]))
        assert e["requested_offset_rad"]*observed<=0
        changes.append(dict(world=w,control=k,pitch_rad_s=e["pitch_rad_s"],target_change_rad=difference,signed_right_hip_change_rad=float(actual[joint]-nominal[joint]),requested_offset_rad=offset))
    d=route.read(stage.REPORT/"decision.json")
    active={v["world"] for v in changes if v["target_change_rad"]>3e-5}
    gains=sorted(active.intersection(d["new_over_accepted_and_both"]))
    result=dict(corrected_packets=len(changes),changed_worlds=sorted(active),verified_common_fixed_gains=gains,
                coverage=d["both_pose_coverage"],maintained=d["maintained_both_repeats"],
                eligible=len(gains)>=2 and d["both_pose_coverage"] and d["maintained_both_repeats"],
                learning_updates=0,independent_seed_used=False,collection_sha256=node["collection_sha256"])
    with (stage.REPORT/"corrected-targets.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["world","control","pitch_rad_s","target_change_rad","signed_right_hip_change_rad","requested_offset_rad"])
        writer.writeheader()
        writer.writerows(changes)
    route.write(stage.REPORT/"target-verdict.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
