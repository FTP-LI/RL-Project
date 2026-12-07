"""Recover the saved training entry and read back both target calculations at the standing handoff."""
import argparse,json
import numpy as np
from getup_native_training_entry import TrainingEntry
from getup_forward_support_feedback import ForwardSupportFeedback
from compare_front_edge_hip import ROOT,checked,geometry,guarded_actor,rollout

OUT=ROOT/"records/reports/getup-native-stand-transfer"

def main(seed,world,contact_repeat=None,ground_reaction=False):
    if ground_reaction and contact_repeat is None:raise ValueError("Choose a repeated native release for ground forces")
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    node=nodes[f"nominal_low_friction_roll_multi_entry_bank_s{seed}"];cf=nodes["getup_dwell_timing"]
    src=checked(ROOT/node["collection"],node["collection_sha256"]);raw=json.loads(src.read_bytes())
    cfg=json.loads(checked(ROOT/cf["protocol"],cf["protocol_sha256"]).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    addr=np.array(raw["qpos_joint_addresses"]);names=cfg["walking"]["joint_names"]
    limits=np.asarray(cfg["environment"]["joint_limits"],np.float32)
    config=dict(model=model,addr=addr,names=names,home=np.asarray(cfg["environment"]["model_home"],np.float32),
        stand=np.asarray(cfg["policy_home"]["stand-and-base"],np.float32),limits=limits,gate=cfg["upright_transfer"],
        actor=guarded_actor(cfg["models"]["stand-and-base"],"cpu"),legs=[j for j,n in enumerate(names) if n.startswith(("left_","right_"))])
    cache=TrainingEntry(seed,world,node["collection_sha256"],cf["protocol_sha256"])
    assert cache.saved
    start=cache.saved["control"];part=next(x for x in raw["chunks"] if x["first"]<=175<=x["last"])
    with np.load(checked(src.parent/part["file"],part["sha256"])) as z:
        i=175-part["first"];q=z["qpos"][i,world];v=z["qvel"][i,world]
    kin=ForwardSupportFeedback(model,addr,names);state=None;rows=[]
    def controller(env,protocol,k,orig,addresses,last,previous,native,meter):
        nonlocal state
        if k<start:return previous[0].cpu().numpy().copy()
        loads=np.array(last[3:6])
        if k==start:state,loads=cache.restore(k,env,config,previous)
        pos=env.sim.data.qpos[0].cpu().numpy().copy();vel=env.sim.data.qvel[0].cpu().numpy().copy()
        obs=env.obs_buf["actor"][0].cpu().numpy().copy();prev=previous[0].cpu().numpy().copy()
        target=state.step(k-start,pos,vel,obs,prev,loads[1:],bool(env.scene["head_ground_contact"].data.found[0].any()))
        elapsed=k-start
        if elapsed<20:return target
        clock=175+elapsed+state.advance
        nominal=state.path[min(clock-175,len(state.path)-1)].copy()
        if clock>=335:nominal+=state.replay.integral
        if clock>=400:
            brake=kin.measure(0,clock,pos,vel,loads[1:]);nominal[kin.indices]-=np.asarray(brake["offset_rad"],np.float32)
        def deliver(goal):
            return prev+np.clip(np.clip(goal,limits[:,0],limits[:,1])-prev,-.04,.04)
        pre=deliver(nominal);entry=state.replay.entry;actor=config["stand"]+state.replay.history
        alpha=0. if entry is None else min(1.,(175+elapsed-entry+1)/config["gate"]["blend_controls"])
        desired=pre+alpha*(actor-pre)
        np.testing.assert_allclose(deliver(desired),target,rtol=0,atol=2e-5)
        rows.append(dict(control=k,clock=clock,alpha=alpha,loads=loads.copy(),projected_gravity=obs[3:6].copy(),previous=prev,
            path_requested=nominal,pre_blend=pre,actor_destination=actor.copy(),desired=desired,delivered=target.copy(),
            actual_angle=pos[addr].copy(),actual_speed=vel[addr-1].copy()))
        return target
    recorder=None
    if contact_repeat is not None:
        from record_loaded_contact_points import PointRecorder
        recorder=PointRecorder()
        if ground_reaction:
            from record_ground_reaction import GroundReactionRecorder
            recorder=GroundReactionRecorder()
    a,qtrace,dt,_=rollout(cfg,seed,q,np.repeat(q[None],376,axis=0),addr,v,175,target_provider=controller,contact_recorder=recorder)
    assert dt==.004 and len(a)==1880
    parent=OUT if recorder is None else OUT.with_name("getup-loaded-contact-motion")/contact_repeat
    if ground_reaction:parent=OUT.with_name("getup-ground-reaction")/contact_repeat
    out=parent/f"seed-{seed}-world-{world}";out.mkdir(parents=True,exist_ok=True)
    if recorder is not None:recorder.save(out/"solved-points.npz")
    np.savez_compressed(out/"transfer.npz",**{key:np.asarray([row[key] for row in rows]) for key in rows[0]},
        qpos=qtrace,measurements=a,joints=names)
    (out/"receipt.json").write_text(json.dumps(dict(seed=seed,world=world,entry=cache.saved,control_packets=len(rows),
        standing_control=None if state.replay.entry is None else state.replay.entry-175+start,learning_updates=0),indent=2))
    print(seed,world,"standing at",state.replay.entry,"verified",len(rows),"packets",flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("seed",type=int);parser.add_argument("world",type=int)
    parser.add_argument("--contact-repeat",choices=("original-a","original-b"))
    parser.add_argument("--ground-reaction",action="store_true")
    a=parser.parse_args();main(a.seed,a.world,a.contact_repeat,a.ground_reaction)
