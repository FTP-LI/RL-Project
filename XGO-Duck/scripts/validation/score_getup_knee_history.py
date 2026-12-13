"""Check the knee history experiment from the shared prefix, ONNX and delivered motor targets."""
from collections import defaultdict
import csv
import numpy as np
import onnxruntime as ort

import test_getup_standing_knee_history as stage
from review_getup_terminal_tilt import main as score
from check_final_standing_components import main as components


def audit(stage=stage):
    route=stage.route
    node=route.read(route.PROJECT)["goal_execution"][stage.KEY]
    file=route.ROOT/node["collection"]
    meta=route.read(file,node["collection_sha256"])
    cfg=route.read(route.ROOT/node["protocol"],node["protocol_sha256"])
    assert meta["late_control"]==stage.LATE==392
    assert cfg["upright_transfer"]["candidate_start_deg"]==19 and cfg["environment"]["criteria"]["tilt_max_deg"]==15
    journal=route.read(file.parent/"standing-transfer.json",meta["standing_transfer_sha256"])
    roles=stage.ROLES[1:]
    names=cfg["walking"]["joint_names"]
    knees=np.array([names.index(side+"_knee") for side in ("left","right")])
    hip=names.index("right_hip_pitch")
    limits=np.asarray(cfg["environment"]["joint_limits"])
    stand=np.array(cfg["policy_home"]["stand-and-base"],np.float32)
    home=np.array(cfg["environment"]["model_home"],np.float32)
    obj=cfg["models"]["stand-and-base"]
    model=route.ROOT/obj["model"]
    assert route.sha(model)==obj["model_sha256"]
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    net=ort.InferenceSession(str(model),opts,providers=["CPUExecutionProvider"])
    def policy(x):
        return stand+net.run(None,{net.get_inputs()[0].name:x[None]})[0][0]
    verdict=route.read(stage.REPORT/"decision.json")
    carry="carry_until_within_rad" in cfg["knee_history"]
    output=[]
    exposed=set()
    first={}
    max_policy_error=max_packet_error=0.
    fork=meta["late_control"]
    for role in roles:
        br=meta["branches"][role]
        folder=file.parent/role
        path=folder/"pre-roll-standing.npz"
        assert route.sha(path)==br["standing_sha256"]
        with np.load(path) as z:
            x=z["actor_input"]
            motor=z["actual_target"]
        by_id=defaultdict(list)
        for p in journal:
            if p["role"]==(roles[0] if p["control"]<fork else role):
                by_id[p["world"]].append(p)
        assert len(by_id)==9
        for w,h in sorted(by_id.items()):
            start=h[0]["first"]
            assert h[0]["control"]==start
            first[role,w]=start
            recorded=[]
            continuing=False
            for j,r in enumerate(h):
                k=r["control"]
                assert k==start+j and r["first"]==start
                prev=np.asarray(r["previous"])
                sent=np.asarray(r["actual"])
                if j:
                    np.testing.assert_allclose(prev,h[j-1]["actual"],atol=3e-5,rtol=0)
                alpha=min(1.,(j+1)/25)
                assert np.isclose(alpha,r["alpha"])
                gaps=np.array(recorded[-3:])
                fired=len(gaps)==3 and bool(np.any(np.all(np.diff(gaps,axis=0)>.04,axis=0)))
                held=carry and role==roles[-1] and continuing
                assert held==r.get("held",False)
                changed=held or (fired and (carry or role==roles[-1]))
                assert fired==r["gap_trigger"] and changed==r["history_replaced"]
                target=np.array(r["standing_target"])
                if alpha==1:
                    recorded.append(np.abs((target-sent)[knees]))
                    continuing=changed and max(recorded[-1])>.04
                if k<fork:
                    assert not fired
                    continue
                obs=x[k-100,w].copy()
                obs[6:20]+=home-stand
                obs[34:48]=np.array(h[j-1]["standing_target"])-stand if j else 0.
                obs[48:]=0.
                normal=policy(obs)
                if changed:
                    obs[34+knees]=prev[knees]-stand[knees]
                actual=policy(obs) if changed else normal
                err=float(max(abs(actual-target)))
                assert err<3e-5,(role,k,w,err)
                max_policy_error=max(max_policy_error,err)
                def packet(q):
                    def clamp(goal):
                        return prev+np.clip(np.clip(goal,*limits.T)-prev,-.04,.04)
                    cmd=clamp((1-alpha)*np.array(r["original_target"])+alpha*q)
                    if not r["head"] and min(r["feet_bw"])>=.1:
                        rate=(-obs[5]*obs[1]+obs[4]*obs[2])/max(1e-6,np.hypot(obs[4],obs[5]))
                        cmd[hip]-=np.sign(rate)*min(.04,.02*max(0.,abs(rate)-.30))
                        cmd=clamp(cmd)
                    return cmd
                motor_error=float(max(abs(packet(actual)-motor[k-100,w])))
                assert motor_error<3e-5,(role,k,w,motor_error)
                max_packet_error=max(max_packet_error,motor_error)
                # Compare the extra packet to a single-shot controller at this very state.
                reference=actual if carry and fired else normal
                difference=sent-packet(reference)
                peak=np.argmax(abs(difference))
                delivered=bool(changed and role==roles[-1] and abs(difference[peak])>3e-5)
                if delivered:
                    exposed.add(w)
                output.append(dict(role=role,world=w,control=k,start=start,trigger=int(fired),
                    replaced=int(changed),extension=int(held and not fired),delivered=int(delivered),peak_joint=names[peak] if delivered else "",
                    delta_rad=difference[peak] if delivered else 0.,previous_left_gap_rad=gaps[-1,0] if len(gaps) else "",
                    previous_right_gap_rad=gaps[-1,1] if len(gaps) else "",observed_speed_rad_s=r["observed_speed"],
                    observed_tilt_deg=r["observed_tilt_deg"],packet_error_rad=motor_error))
    with (stage.REPORT/"history-delivery.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    with (stage.REPORT/"first-packet.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["role","world","start"])
        writer.writerows([*k,v] for k,v in first.items())
    gains=sorted(exposed.intersection(verdict["new_over_accepted_and_both"]))
    info=dict(checked_packets=len(output),max_policy_error_rad=max_policy_error,max_motor_error_rad=max_packet_error,
              replacement_packets=sum(r["replaced"] for r in output if r["role"]==roles[-1]),extension_packets=sum(r["extension"] for r in output),delivered_packets=sum(r["delivered"] for r in output),
              delivery_worlds=sorted(exposed),verified_common_fixed_gains=gains,
              coverage=verdict["both_pose_coverage"],maintained=verdict["maintained_both_repeats"],
              eligible=len(gains)>=2 and verdict["both_pose_coverage"] and verdict["maintained_both_repeats"],
              learning_updates=0,reserved_seed_used=False)
    route.write(stage.REPORT/"target-verdict.json",info)
    print(info,flush=True)


if __name__=="__main__":
    score("score",stage)
    components(stage.STAGE)
    audit()
