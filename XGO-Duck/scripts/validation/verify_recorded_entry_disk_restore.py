"""Reload the trusted native fork into a new 896-world process and capture the first roll controls."""
from pathlib import Path
from unittest.mock import patch
import csv
import fcntl
import json
import numpy as np
import torch
import warp as wp
import mjlab.tasks
from run_recorded_entry_native_return import KEY, REPORT, PLAN, route, StandingFork
from capture_route_guard_frame import recording_guard
import nominal_skill_composition_controller as composition
from getup_release_fork_state import digest,signature
from roll_endpoint_readback_capture import EndpointReadback
from run_continuous_roll_stand_walk import capture
from run_nominal_roll_closed_loop_timestep import SolverClock
from local_getup_scale import gpu_sample


def restore_file(fork,path,expected):
    # Only open a locally created, checksum-verified snapshot from the registered collection.
    payload=torch.load(path,weights_only=False)
    plant=fork.plant
    stored=dict(zip(payload["names"],payload["values"],strict=True))
    names=[s[0] for s in plant.slots]
    assert set(stored)==set(names),sorted(set(stored)^set(names))
    for i,(name,live) in enumerate(zip(names,plant.values,strict=True)):
        value=stored[name]
        if isinstance(live,wp.array):
            if live.size:live.assign(value)
        else:plant.values[i]=value
    plant.rng=payload["rng"]
    plant.expected=plant.signatures(plant.values,plant.rng)
    fork.fields=payload["controller"];fork.expected=digest(signature(fork.fields))
    readback=fork.restore()
    assert readback==expected
    return readback


def main(online=False):
    stage="online_route_with_entry_snapshots" if online else KEY
    node=route.read(route.PROJECT)["goal_execution"][stage]
    report=route.ROOT/"records/reports"/stage.replace("_","-")
    plan=route.read(route.ROOT/node["protocol"],node["protocol_sha256"])
    f=route.ROOT/node["collection"];c=route.read(f,node["collection_sha256"])
    snapshot=f.parent/"roll-entry-state.pt"
    if online:
        recovered=route.read(report/"entry-recovery.json")
        snapshot=route.ROOT/recovered["snapshot"];sha=recovered["sha256"]
    else:sha=c["full_snapshot_sha256"]
    assert route.sha(snapshot)==sha
    role="selected-first";proof=route.read(f.parent/role/"roll-snapshot.json")
    b=c["branches"][role]
    def read_at(k):
        part,=[p for p in b["chunks"] if p["first"]<=k<=p["last"]]
        path=f.parent/role/part["file"];assert route.sha(path)==part["sha256"]
        with np.load(path) as z:
            i=k-part["first"];return {key:z[key][i] for key in ("active","qpos","qvel","foot_contact","head_contact")}
    start=read_at(600)
    with patch.object(route.parent,"config",route.release.base.configured),patch.object(route.release.comparison.feedback,"components",route.driver.isolated_components):
        env=route.parent.cuda_env(plan)
        try:
            obs,_=env.reset(seed=1257)
            actors=route.parent.load_actors(plan,env.device,lambda:plan["composition"]["release_control"])
            actors["getup"](route.parent.base.shared.td("actor",obs["actor"].clone()))
            ctl=composition.Composition(plan,actors,env.device)
            ctl.roll.networks["roll"]=actors[plan["cross_comparison"]["roll_by_role"][role]]
            env.step(torch.zeros((896,14),device=env.device))  # Allocate lazy reward and contact buffers before rebinding. 
            if not hasattr(env,"_getup_contact_audits"):env._getup_contact_audits=[]
            gpu=gpu_sample();cap=plan["composition"]["observer"]["gpu_memory_fraction_limit"]
            fork=StandingFork(env,ctl,actors["getup"],int((gpu["total_mib"]*cap-gpu["used_mib"])*1024**2))
            restore_file(fork,snapshot,proof)
            np.testing.assert_array_equal(env.sim.data.qpos.cpu().numpy(),start["qpos"])
            np.testing.assert_array_equal(env.sim.data.qvel.cpu().numpy(),start["qvel"])
            route.write(report/"disk-state-readback.json",dict(snapshot_sha256=sha,restored=proof,all_world_qpos_qvel_exact=True))
            alive=start["active"].copy();robot=env.scene["robot"]
            joints,_=robot.find_joints(plan["walking"]["joint_names"],preserve_order=True)
            feet,_=robot.find_sites(("left_foot","right_foot"),preserve_order=True)
            head=robot.find_bodies("jaw_soft")[0][0]
            bounds=np.array(plan["environment"]["joint_limits"]);tol=np.deg2rad(plan["roll_route"]["roll"]["actual_joint_limit_tolerance_deg"])
            endpoint=EndpointReadback(env,report);endpoint.rows=[None]*601
            term=env.action_manager.get_term("joint_pos");process=term.process_actions
            clock=SolverClock(env,report,plan);clock.select(4)
            def apply(raw):
                process(raw);ctl.apply(term,previous,k,action)
                rule=plan["neck_test"]
                if rule["first"]<=k<rule["stop"]:
                    m=torch.as_tensor(action.mode==composition.ROLLING,device=env.device)
                    ix=plan["walking"]["joint_names"].index("neck_pitch")
                    dest=(term._processed_actions[m,ix]+rule["offset_rad"]).clamp(*bounds[ix])
                    for name in ("requested_target","projected_destination","previous_target","_processed_actions"):
                        getattr(term,name)[m,ix]=dest
            rows=[];stop=None;poses=[];admission=None
            with patch.object(term,"process_actions",apply),patch.object(env.sim,"step",clock.step),patch.object(composition,"check_state",recording_guard(report/"disk-protected")):
                for k in range(600,1126 if online else 616):
                    if k==660:clock.select(2)
                    if k==1050:clock.select(1)
                    previous=term.previous_target.clone();action=ctl.action(k,env.obs_buf["actor"].clone(),previous)
                    if k==1125:
                        reached=np.asarray(action.mode)==composition.COMMAND
                        admission={name:int(reached[ids].sum()) for name,ids in plan["seven_command"]["groups"].items()}
                        break
                    _,_,done,timeout,_=env.step(action.raw)
                    assert not timeout.any()
                    alive &= ~done.cpu().numpy()
                    endpoint.capture()
                    frame=capture(env,endpoint,alive,joints,head,feet,bounds,tol)
                    poses.append(frame["qpos"][216].copy())
                    try:ctl.observe_roll(k+1,frame)
                    except AssertionError as exc:
                        if not exc.args or not isinstance(exc.args[0],dict) or exc.args[0].get("reason")!="head-penetration-exceeded":raise
                        stop=exc.args[0]
                    ctl.observe_base_stand(k+1,frame)
                    rows.append(dict(step=k+1,right=int(frame["foot_contact"][216,1]),head=int(frame["head_contact"][216]),
                        trunk_height=float(frame["qpos"][216,2]),angular_speed=float(np.linalg.norm(frame["angular_velocity"][216]))))
                    if stop:break
            np.savez_compressed(report/"disk-world216-poses.npz",qpos=poses)
            with (report/"disk-continuation.csv").open("w",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
            meta=dict(snapshot_sha256=sha,restored=proof,worlds=896,steps=len(rows),last=rows[-1],at615=next((r for r in rows if r["step"]==615),None),guard=stop,command_admission=admission)
            route.write(report/"disk-restore.json",meta);print(meta,flush=True)
        finally:env.close()


if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        import sys
        main("--online" in sys.argv[1:])



