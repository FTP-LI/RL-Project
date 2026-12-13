"""Collect training-only full-blend states after the qualified path timing change."""
import json
import csv
import fcntl
import numpy as np
from pathlib import Path
from getup_native_training_entry import TrainingEntry
from compare_front_edge_hip import ROOT,checked,geometry,guarded_actor,rollout
from review_native_stand_transfer import CASES
from standing_yaw_damping import correction

OUT=ROOT/"records/experiments/getup-second-dwell-training"
REPORT=ROOT/"records/reports/getup-second-dwell-training"
def capture(seed,w):
    assert seed in (1262,1263)
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    dev=nodes["getup_second_dwell"]
    gate=json.loads(checked(ROOT/dev["gate"],dev["gate_sha256"]).read_bytes())
    assert gate["eligible"] and set(gate["common_gains"])=={176,677}
    node=nodes[f"nominal_low_friction_roll_multi_entry_bank_s{seed}"]
    base=nodes["getup_dwell_timing"]
    src=checked(ROOT/node["collection"],node["collection_sha256"])
    raw=json.loads(src.read_bytes())
    cfg=json.loads(checked(ROOT/base["protocol"],base["protocol_sha256"]).read_bytes())
    approved=json.loads(checked(ROOT/dev["protocol"],dev["protocol_sha256"]).read_bytes())
    assert cfg["models"]["stand-and-base"]==approved["models"]["stand-and-base"] and cfg["composition"]["foot_friction"]==.8
    settings=dict(approved["upright_transfer"],tilt_deg=19.)
    addr=np.array(raw["qpos_joint_addresses"])
    joint=cfg["walking"]["joint_names"]
    assert joint==approved["walking"]["joint_names"]
    assert np.array_equal(addr,np.arange(7,21))
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    config=dict(model=model,addr=addr,names=joint,home=np.asarray(cfg["environment"]["model_home"],np.float32),
        stand=np.asarray(cfg["policy_home"]["stand-and-base"],np.float32),limits=np.asarray(cfg["environment"]["joint_limits"],np.float32),
        gate=settings,actor=guarded_actor(cfg["models"]["stand-and-base"],"cpu"),
        legs=[j for j,n in enumerate(joint) if n.startswith(("left_","right_"))])
    cache=TrainingEntry(seed,w,node["collection_sha256"],base["protocol_sha256"])
    assert cache.saved
    start=cache.saved["control"]
    part=next(x for x in raw["chunks"] if x["first"]<=175<=x["last"])
    with np.load(checked(src.parent/part["file"],part["sha256"])) as z:
        i=175-part["first"];q=z["qpos"][i,w];v=z["qvel"][i,w]
    state=None
    gap=[]
    changed=[]
    samples={}
    packets=[]
    knots=[]
    knees=[joint.index(s+"_knee") for s in ("left","right")]
    hip=joint.index("right_hip_pitch")
    def control(env,protocol,k,orig,addresses,last,previous,native,meter):
        nonlocal state
        if k<start:return previous[0].cpu().numpy().copy()
        loads=np.array(last[3:6])
        if k==start:state,loads=cache.restore(k,env,config,previous)
        pos=env.sim.data.qpos[0].cpu().numpy().copy()
        vel=env.sim.data.qvel[0].cpu().numpy().copy()
        obs=env.obs_buf["actor"][0].cpu().numpy().copy()
        prev=previous[0].cpu().numpy().copy()
        head=bool(env.scene["head_ground_contact"].data.found[0].any())
        internal=175+k-start
        clk=internal+state.advance
        if 352<=clk<375 and not changed:
            plateau=state.path[clk-175-5:200]
            if abs(plateau-plateau[-1]).max()<1e-7 and min(loads[1:])>=.1 and abs(vel[addr-1]).max()<=.1:
                changed.append((k,375-clk))
                state.advance+=375-clk
        law=state.replay
        if law.entry is not None and internal-law.entry==24:
            # Restore the motor low-pass filter and delayed commands as well as qpos and qvel.
            import torch
            from getup_release_fork_state import tensor_fields
            aux={}
            for index,act in enumerate(env.scene["robot"].actuators):
                delay=act._delay_buffer
                inner=act._bam_model.actuator
                for tag,source,names in (("bam",inner,set(tensor_fields(inner))|{"q_target_smooth"}),
                                         ("lag",delay,("_current_lags","_step_count","_phase_offsets")),
                                         ("ring",delay._buffer,("_pointer","_buffer","_num_pushes"))):
                    for key in names:
                        value=getattr(source,key)
                        if value is not None:
                            aux[f"{index}.{tag}.{key}"]=value.detach().cpu().numpy().copy() if torch.is_tensor(value) else np.asarray(value)
            aux["initial_position"]=pos
            aux["initial_command"]=prev
            np.savez_compressed(OUT/f"motor-{seed}-{w}.npz",**aux)
            print("MOTOR",seed,w,{k:v.shape for k,v in aux.items()})
            samples.update(qpos=pos,qvel=vel,previous=prev,history=law.history.copy(),actor=obs,loads=loads,
                           head=np.asarray(head),step=np.asarray(k),seed=np.asarray(seed),world=np.asarray(w))
        if len(gap)==3 and np.any((np.diff(gap,axis=0)>.04).all(axis=0)):
            law.history[knees]=prev[knees]-config["stand"][knees]
            knots.append(k)
        target=state.step(k-start,pos,vel,obs,prev,loads[1:],head)
        if law.entry is not None:
            if not head and min(loads[1:])>=.10:
                rate=(-obs[5]*obs[1]+obs[4]*obs[2])/max(1e-6,np.hypot(obs[4],obs[5]))
                modified=np.clip(target[hip]+correction(rate,.02),*config["limits"][hip])
                target[hip]=prev[hip]+np.clip(modified-prev[hip],-.04,.04)
            if internal-law.entry>=24:
                gap.append(abs((config["stand"]+law.history-target)[knees]))
                del gap[:-3]
        packets.append(target.copy())
        return target
    a,pose,dt,_=rollout(cfg,seed,q,np.repeat(q[None],376,axis=0),addr,v,175,target_provider=control)
    assert dt==.004 and len(a)==1880
    dest=OUT/f"entry-{seed}-{w}.npz"
    if dest.exists():
        with np.load(dest) as original:
            diff=float(np.max(abs(original["qpos"]-samples["qpos"])))
            print("RECAPTURE_POSITION_DELTA",diff)
            np.savez_compressed(OUT/f"repeat-{seed}-{w}.npz",**samples,controls=np.asarray(packets),trajectory=pose,measurements=a)
    else:
        np.savez_compressed(dest,**samples,controls=np.asarray(packets),trajectory=pose,measurements=a)
    return dict(seed=seed,world=w,dwell_control=changed[0][0] if changed else "",skipped_ms=20*changed[0][1] if changed else 0,
                blend_start=state.replay.entry-175+start if state.replay.entry is not None else "",
                full_control=int(samples["step"]) if samples else "",knee_events=len(knots),source=cache.saved["sha256"])

def main():
    REPORT.mkdir(exist_ok=True)
    rows=[]
    table="motor-entries.csv" if (REPORT/"entries.csv").exists() else "entries.csv"
    for seed,w in CASES:
        row=capture(seed,w)
        rows.append(row)
        print("TRAINING_ENTRY",row,flush=True)
        with (REPORT/table).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=row)
            writer.writeheader()
            writer.writerows(rows)
    assert len(rows)==6 and all(r["skipped_ms"]>0 and r["full_control"] for r in rows)
    print("TRAINING_ENTRY_EXIT_CODE=0",flush=True)

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
