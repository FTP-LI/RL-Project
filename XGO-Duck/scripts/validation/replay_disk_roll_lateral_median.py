"""Compare original and single-input roll entries using a verified per-arm native checkpoint."""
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


from verify_recorded_entry_disk_restore import restore_file

STAGE="roll-entry-lateral-median"
ROOT=route.ROOT
REPORT=ROOT/"records/reports"/STAGE


def run(role, arm):
    report=ROOT/"records/evaluations"/STAGE/role/arm
    report.mkdir(parents=True,exist_ok=False)
    node=route.read(route.PROJECT)["goal_execution"]["online_route_with_entry_receipts"]
    plan=route.read(ROOT/node["protocol"],node["protocol_sha256"])
    f=ROOT/node["collection"];c=route.read(f,node["collection_sha256"])
    branch=f.parent/role;b=c["branches"][role];snapshot=branch/"roll-entry-state.pt"
    sha=b["full_snapshot_sha256"];assert route.sha(snapshot)==sha
    proof=route.read(branch/"entry-file.json")["restore"]
    pre=branch/"pre-roll-standing.npz";assert route.sha(pre)==b["standing_sha256"]
    with np.load(pre) as z:
        lateral=np.median(z["actor_input"][-20:,:,4],axis=0)
    receipt,=(entry for entry in b["boundaries"] if entry["control"]==600)
    file=branch/receipt["file"];assert route.sha(file)==receipt["sha256"]
    with np.load(file) as z:
        entry_input=z["actor_input"];original=z["actual_target"];original_mode=z["mode"]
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
            route.write(report/"disk-state-readback.json",dict(snapshot_sha256=sha,restored=proof,all_world_qpos_qvel_exact=True,role=role,arm=arm))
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
                for k in range(600,1126):
                    if k==660:clock.select(2)
                    if k==1050:clock.select(1)
                    previous=term.previous_target.clone()
                    sensed=env.obs_buf["actor"].clone()
                    active=original_mode==composition.ROLLING
                    if k==600 and arm=="lateral-median":
                        sensed[active,4]=torch.as_tensor(lateral[active],device=env.device)
                    action=ctl.action(k,sensed,previous)
                    if k==600:
                        np.testing.assert_array_equal(action.mode,original_mode)
                        expected=entry_input.copy()
                        if arm=="lateral-median":expected[active,4]=lateral[active]
                        np.testing.assert_allclose(action.actor_input[active],expected[active],atol=3e-5,rtol=0)
                    if k%50==0:print("ROLL_MEDIAN",role,arm,k,flush=True)
                    if k==1125:
                        reached=np.asarray(action.mode)==composition.COMMAND
                        admission={name:int(reached[ids].sum()) for name,ids in plan["seven_command"]["groups"].items()}
                        break
                    _,_,done,timeout,_=env.step(action.raw)
                    assert not timeout.any()
                    alive &= ~done.cpu().numpy()
                    if k==600:
                        sent=term._processed_actions.cpu().numpy().copy()
                        if arm!="lateral-median":
                            np.testing.assert_allclose(sent[active],original[active],atol=3e-5,rtol=0)
                        np.savez_compressed(report/"entry.npz",worlds=np.flatnonzero(active),
                            target=sent[active],original=original[active],lateral=lateral[active])
                    endpoint.capture()
                    frame=capture(env,endpoint,alive,joints,head,feet,bounds,tol)
                    poses.append(frame["qpos"][244].copy())
                    try:ctl.observe_roll(k+1,frame)
                    except AssertionError as exc:
                        if not exc.args or not isinstance(exc.args[0],dict) or exc.args[0].get("reason")!="head-penetration-exceeded":raise
                        stop=exc.args[0]
                    ctl.observe_base_stand(k+1,frame)
                    rows.append(dict(step=k+1,right=int(frame["foot_contact"][244,1]),head=int(frame["head_contact"][244]),
                        trunk_height=float(frame["qpos"][244,2]),angular_speed=float(np.linalg.norm(frame["angular_velocity"][244]))))
                    if stop:break
            np.savez_compressed(report/"world-244-poses.npz",qpos=poses)
            with (report/"disk-continuation.csv").open("w",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
            entered=np.flatnonzero(original_mode==composition.ROLLING)
            landed=np.flatnonzero(ctl.roll_route.stand_at>=0)
            admitted=np.flatnonzero(reached) if admission is not None else []
            assert set(admitted)<=set(landed)<=set(entered)
            assert stop is not None or len(rows)==525
            meta=dict(snapshot_sha256=sha,restored=proof,worlds=896,entered=entered.tolist(),landed=landed.tolist(),
                      admitted=list(map(int,admitted)),guard=stop,command_admission=admission,role=role,arm=arm,
                      steps=len(rows),learning_updates=0,independent_seed_used=False)
            route.write(report/"result.json",meta)
            print("ROLL_MEDIAN_RESULT",role,arm,len(landed),admission,flush=True)
        finally:env.close()


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("role",choices=("selected-first","selected-repeat"))
    parser.add_argument("arm",choices=("original-a","original-b","lateral-median"))
    args=parser.parse_args()
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(args.role,args.arm)
