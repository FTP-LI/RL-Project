"""Exercise live trajectory selection and motor control without supplying any saved joint path."""
import argparse
import csv
import json
import numpy as np
from evaluate_getup_dual_pose_route import guarded_actor
from getup_measured_route_control import MeasuredRise
from replay_training_head_floor import rollout
from screen_getup_terminal_height_reserve import ROOT, checked, geometry

def main(seed,bank_world=None):
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    ref=nodes[f"nominal_low_friction_roll_multi_entry_bank_s{seed}"]
    f=checked(ROOT/ref["collection"],ref["collection_sha256"])
    collection=json.loads(f.read_bytes())
    part=next(x for x in collection["chunks"] if x["first"]<=175<=x["last"])
    cfgref=nodes["getup_dwell_timing"]
    cfg=json.loads(checked(ROOT/cfgref["protocol"],cfgref["protocol_sha256"]).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"];addr=np.array(collection["qpos_joint_addresses"])
    controller=dict(model=model,addr=addr,names=names,home=np.asarray(cfg["environment"]["model_home"],np.float32),
        stand=np.asarray(cfg["policy_home"]["stand-and-base"],np.float32),limits=np.asarray(cfg["environment"]["joint_limits"],np.float32),
        gate=cfg["upright_transfer"],actor=guarded_actor(cfg["models"]["stand-and-base"],"cpu"),
        legs=[i for i,n in enumerate(names) if n.startswith(("left_","right_"))])
    # Select the first feasible world in bank order, excluding the two previously studied poses.
    archive=ROOT/"records/reports/getup-training-entry-screen"
    studied=json.loads((archive/f"seed-{seed}-example.json").read_bytes())["world"]
    with (archive/f"seed-{seed}.csv").open() as stream:
        eligible=sorted({int(r["world"]) for r in csv.DictReader(stream) if int(r["eligible"])})
    world=next(w for w in eligible if w!=studied) if bank_world is None else bank_world
    assert world in eligible
    with np.load(checked(f.parent/part["file"],part["sha256"])) as z:
        i=175-part["first"];q=z["qpos"][i,world];v=z["qvel"][i,world]
        assert z["mode"][i,world]==0
    state=None;entry=None;attempts=[];commands=[]
    def control(env,protocol,k,original,addresses,last,previous,native,meter):
        nonlocal state,entry
        pose=env.sim.data.qpos[0].cpu().numpy().copy();prev=previous[0].cpu().numpy().copy()
        loads=np.asarray(last[3:6])
        if state is None and k<=190:
            state,packet=MeasuredRise.from_sensors(model,protocol,controller,pose,loads,0,prev)
            attempts.append(dict(control=k,**packet))
            if state is not None:entry=k
        if state is None:return prev
        target=state.step(k-entry,pose,env.sim.data.qvel[0].cpu().numpy(),env.obs_buf["actor"][0].cpu().numpy(),
                          prev,loads[1:],bool(env.scene["head_ground_contact"].data.found[0].any()))
        assert abs(target-prev).max()<=.040002
        commands.append(target.copy())
        return target
    # The harness initializes the first command at the measured joint angles; all subsequent commands come from sensors.
    hold=np.repeat(q[None,:],376,axis=0)
    a,poses,dt,_=rollout(cfg,seed,q,hold,addr,v,175,target_provider=control)
    assert dt==.004 and a[-1,0]==550
    folder=ROOT/"records/reports/getup-portable-unseen-entry";folder.mkdir(exist_ok=True)
    if bank_world is not None:
        folder=ROOT/"records/reports/getup-portable-entry-bank"/f"seed-{seed}"
        folder.mkdir(exist_ok=True,parents=True)
    name=f"seed-{seed}" if bank_world is None else f"world-{world}"
    np.savez_compressed(folder/f"{name}.npz",measurements=a,qpos=poses,targets=np.asarray(commands))
    support=(a[:,3]<=.01)&(a[:,4:6].min(axis=1)>=.1)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)
    fails=np.flatnonzero(~support)
    result=dict(seed=seed,world=world,previous_example=studied,entry=entry,attempts=attempts,last_tilt_deg=a[-1,7],
        terminal_support_ms=4*(len(a)-1-fails[-1] if len(fails) else len(a)),samples=len(a),source=ref["collection_sha256"],
        protocol=cfgref["protocol_sha256"],warmup="hold last command until eligible; native motor histories initialized at control 175")
    result["terminal_support_ms"]=int(result["terminal_support_ms"])
    (folder/f"{name}.json").write_text(json.dumps(result,indent=2))
    print(seed,world,entry,result["terminal_support_ms"],a[-1,7],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("seed",type=int,choices=[1262,1263])
    p.add_argument("--bank",action="store_true",help="Evaluate every geometry-eligible world in the training bank")
    args=p.parse_args()
    if args.bank:
        source=ROOT/"records/reports/getup-training-entry-screen"/f"seed-{args.seed}.csv"
        with source.open() as stream:
            worlds=sorted({int(r["world"]) for r in csv.DictReader(stream) if int(r["eligible"])})
        for world in worlds:
            folder=ROOT/"records/reports/getup-portable-entry-bank"/f"seed-{args.seed}"
            report=folder/f"world-{world}.json"
            if report.exists():
                saved=json.loads(report.read_bytes())
                with np.load(folder/f"world-{world}.npz") as z:
                    assert saved["world"]==world and saved["seed"]==args.seed and saved["samples"]==len(z["measurements"])==1880
                continue
            main(args.seed,world)
    else:main(args.seed)
