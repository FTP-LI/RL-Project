"""Verify measured dwell eligibility and the first motor difference on the same observation."""
import csv
import numpy as np
import test_getup_second_dwell as stage
from review_getup_terminal_tilt import main as score
from check_final_standing_components import main as components


def audit():
    route=stage.route
    node=route.read(route.PROJECT)["goal_execution"][stage.KEY]
    src=route.ROOT/node["collection"]
    meta=route.read(src,node["collection_sha256"])
    cfg=route.read(route.ROOT/node["protocol"],node["protocol_sha256"])
    assert meta["late_control"]==stage.LATE==317
    def records(name,key):
        return route.read(src.parent/(name+".json"),meta[key+"_sha256"])
    transfers=records("standing-transfer","standing_transfer")
    adjust=records("settled-leg-adjustment","adjustment")
    pulses=records("dwell","dwell")
    events={r["world"]:r for r in pulses}
    assert len(events)==len(pulses)
    roles=stage.ROLES[1:]
    names=cfg["walking"]["joint_names"]
    leg=[i for i,n in enumerate(names) if n.startswith(("left_","right_"))]
    limits=np.array(cfg["environment"]["joint_limits"])
    join={(r["role"],r["world"]):r["first"] for r in transfers}
    with (stage.REPORT/"first-packet.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["role","world","start"])
        writer.writerows([*key,start] for key,start in join.items())
    readings={(r["role"],r["world"],r["control"]):r for r in adjust}
    def record(role,w,k):
        return readings[roles[0] if k<317 else role,w,k]
    worlds=sorted({r["world"] for r in adjust})
    assert len(worlds)==9
    addr=np.array(meta["qpos_joint_addresses"])
    states={}
    motors={}
    for role in roles:
        br=meta["branches"][role]
        folder=src.parent/role
        p=folder/"pre-roll-standing.npz"
        assert route.sha(p)==br["standing_sha256"]
        with np.load(p) as z:
            motors[role]=z["actual_target"][200:300][:,worlds]
        chunk=next(c for c in br["chunks"] if c["first"]==301)
        assert route.sha(folder/chunk["file"])==chunk["sha256"]
        with np.load(folder/chunk["file"]) as z:
            states[role]=(z["joint_positions"][:,worlds],z["qvel"][:,worlds][:,:,addr-1])
        if role!=roles[0]:
            for a,b in zip(states[role],states[roles[0]]):
                a[:17]=b[:17]
            motors[role][:17]=motors[roles[0]][:17]
    rows=[]
    changed=set()
    roles_a,roles_b,cand=roles
    for i,w in enumerate(worlds):
        ref={r["path_control"]:r for r in adjust if r["role"]==roles_a and r["world"]==w}
        nominal=np.array([ref[k]["nominal_rad"] for k in range(347,375)])
        assert np.max(np.abs(nominal-nominal[-1]))<1e-7
        # Prior to the first advance the path and real clock differ by a fixed offset.
        entry=next(r for r in adjust if r["role"]==roles_a and r["world"]==w and r["path_control"]==352)
        first=entry["control"]
        assert first>=317
        q,qd=states[cand]
        when=next((k for k in range(first,first+23) if min(record(cand,w,k)["foot_load_bw"])>=.1
                   and np.max(abs(qd[k-301,i]))<=.10),None)
        e=events.get(w)
        if e is None:
            assert when is None
            rows.append(dict(world=w,step="",skipped_ms=0,first_changed="",joint="",delta_rad=0.,
                             original_a=join.get((roles_a,w)),original_b=join.get((roles_b,w)),candidate=join.get((cand,w))))
            continue
        k0=e["k"]
        assert k0==when and e["clock"]==352+k0-first and e["skip"]==375-e["clock"]
        assert abs(e["peak_speed"]-np.max(abs(qd[k0-301,i])))<1e-5
        np.testing.assert_allclose(e["feet"],record(cand,w,k0)["foot_load_bw"],atol=1e-6)
        # Compare both choices with identical motor memory and leg integrator on each frame.
        delta=0.
        first_change=joint=None
        for k in range(k0,k0+min(25,e["skip"]+1)):
            r=record(cand,w,k)
            assert r["path_control"]==375+k-k0
            assert r["path_control"]<400
            corr=np.asarray(record(cand,w,k-1)["requested_offset_rad"])
            prev=motors[cand][k-301,i]
            def command(goal):
                integral=corr.copy()
                if r["supported"]:
                    integral[leg]=np.clip(corr[leg]+.1*(goal[leg]-q[k-301,i,leg]),-.12,.12)
                return prev+np.clip(np.clip(goal+integral,*limits.T)-prev,-.04,.04)
            motor=motors[cand][k-300,i]
            np.testing.assert_allclose(command(np.asarray(r["nominal_rad"])),motor,atol=3e-5,rtol=0)
            diff=motor-command(np.asarray(ref[e["clock"]+k-k0]["nominal_rad"]))
            peak=int(np.argmax(abs(diff)))
            if abs(diff[peak])>3e-5:
                first_change=k
                joint=names[peak]
                delta=float(diff[peak])
                changed.add(w)
                break
        rows.append(dict(world=w,step=k0,skipped_ms=e["skip"]*20,first_changed=first_change,joint=joint,
                         delta_rad=delta,original_a=join.get((roles_a,w)),original_b=join.get((roles_b,w)),candidate=join.get((cand,w))))
    with (stage.REPORT/"dwell-delivery.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    d=route.read(stage.REPORT/"decision.json")
    gains=sorted(changed.intersection(d["new_over_accepted_and_both"]))
    info=dict(triggered=sorted(events),delivery_worlds=sorted(changed),verified_common_fixed_gains=gains,
              maintained=d["maintained_both_repeats"],coverage=d["both_pose_coverage"],
              eligible=len(gains)>=2 and d["maintained_both_repeats"] and d["both_pose_coverage"],
              geometry=meta["geometry_cache"],learning_updates=0,reserved_seed_used=False)
    route.write(stage.REPORT/"target-verdict.json",info)
    print(info,flush=True)

if __name__=="__main__":
    score("score",stage)
    components(stage.STAGE)
    audit()
