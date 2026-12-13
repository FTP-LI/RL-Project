"""Reconstruct the exact saved roll release, then branch only at the command boundary."""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
import fcntl,sys,time
import torch
import numpy as np
import replay_disk_roll_lateral_median as replay
from run_recorded_entry_native_return import archive
from analyze_walk_speed_tracking import ROOT,EXP,OUT,RAW,CFG,ROLES,NAMES,read,dump,digest,sources
from verify_nominal_skill_composition import recovery_and_standing,score_commands

route=replay.route
cmp=replay.composition
BASE=cmp.SevenCommandTurnFeedbackController
def cpu(x):return x.detach().cpu().numpy().copy()
def inputs(plan,settings):
    # One arm changes only the forward plateau. The other probes local lateral response.
    tuning=dict(plan['forward_input_route'])
    if 'internal_input_m_s' in settings:tuning.update(settings)
    class Mapped(BASE):
        def advance(self,k,sensed):
            x,bridge=super().advance(k,sensed)
            active=self.mode==cmp.COMMAND
            if k>1125+tuning["delay_controls"]:
                x[self.forward_worlds & active,48]=float(route.matched.forward.modeled_x(tuning,k))
            if k>=1125 and "absolute_y_input" in settings:
                for side,sign in (("strafe-left",1),("strafe-right",-1)):
                    ids=plan["seven_command"]["groups"][side]
                    x[ids,49]=torch.where(active[ids],sign*settings["absolute_y_input"],x[ids,49])
            return x,bridge
    return Mapped

def make_fork(env,ctl,actors,plan):
    gpu=replay.gpu_sample()
    limit=gpu["total_mib"]*plan["composition"]["observer"]["gpu_memory_fraction_limit"]-gpu["used_mib"]
    return replay.StandingFork(env,ctl,actors["getup"],int(limit*1024**2))
def prior(plan,ledger,role):
    # The recorded start and hold are upstream of every intervention.
    folder=ROOT/plan["record"]; data=[]
    keys=("mode","height","quaternion","angular_velocity","original_feet","active","qpos")
    for sub,branch in (("shared",ledger["prefix"]),(role,ledger["branches"][role])):
        for chunk in branch["chunks"]:
            if chunk["first"]>600:break
            p=folder/sub/chunk["file"];assert digest(p)==chunk["sha256"]
            with np.load(p) as z:data.append({key:z[key] for key in keys})
    t={k:np.concatenate([row[k] for row in data]) for k in keys}
    assert len(t["mode"])==600
    j=t['qpos'][...,ledger['qpos_joint_addresses']]
    lo,hi=np.asarray(plan["environment"]["joint_limits"]).T
    tol=np.deg2rad(plan['environment']['applied_joint_limit_tolerance_deg'])
    t.update(foot_contact=t["original_feet"],joint_envelope_ok=((j>=lo-tol)&(j<=hi+tol)).all(-1))
    assert digest(folder/"initial.npz")==ledger["initial_sha256"] and digest(folder/"release-poses.npz")==ledger["release_sha256"]
    with np.load(folder/"initial.npz") as init:
        getup,stand,details=recovery_and_standing(plan,folder,t,init,t)
    assert details["functional_coverage_gate"]
    return getup & stand,t["qpos"][-1],t["active"][-1],details

@contextmanager
def setup(plan):
    with patch.object(route.parent,"config",route.release.base.configured),patch.object(route.release.comparison.feedback,"components",route.driver.isolated_components):
        env=route.parent.cuda_env(plan)
        try:
            obs,_=env.reset(seed=1257)
            with np.load(ROOT/plan["friction_development"]["startup_fields"]) as check:
                for key in route.release.base.RESET_FIELDS:
                    np.testing.assert_array_equal(cpu(getattr(env.sim.model,key)),check['expanded_'+key],err_msg=key)
            actors=route.parent.load_actors(plan,env.device,lambda:plan["composition"]["release_control"])
            actors["getup"](route.parent.base.shared.td("actor",obs["actor"].clone()))
            env.step(torch.zeros((896,14),device=env.device))
            if not hasattr(env,"_getup_contact_audits"):env._getup_contact_audits=[]
            yield env,actors
        finally:env.close()

def trial(env,actors,plan,ledger,cfg,role,arm):
    prefix=arm=="entry"
    folder=RAW/role;out=folder/arm
    assert not out.exists() or not any(out.iterdir()),out
    out.mkdir(exist_ok=True,parents=True)
    start,end=(600,1125) if prefix else (1125,2125)
    source=ROOT/plan['record']/role if prefix else folder/'entry'
    snapshot=source/("roll-entry-state.pt" if prefix else "command-entry.pt")
    receipt=read(source/"entry-file.json")
    assert digest(snapshot)==receipt["sha256"]
    if prefix:assert receipt["sha256"]==ledger['branches'][role]['full_snapshot_sha256']
    settings={} if prefix else cfg["arms"][arm]
    with patch.object(cmp,"SevenCommandTurnFeedbackController",inputs(plan,settings)):
        ctl=cmp.Composition(plan,actors,env.device)
    ctl.roll.networks["roll"]=actors[plan["cross_comparison"]["roll_by_role"][role]]
    fork=make_fork(env,ctl,actors,plan)
    replay.restore_file(fork,snapshot,receipt["restore"])
    del fork
    assert env.common_step_counter==start and env._sim_step_counter==start*5
    if prefix:
        upstream,expected,alive,details=prior(plan,ledger,role)
        route.write(out/"postures.json",details)
    else:
        with np.load(source/"boundary.npz") as f:upstream,expected,alive=(f[k] for k in ("eligible","qpos","active"))
    np.testing.assert_array_equal(cpu(env.sim.data.qpos),expected)
    robot=env.scene["robot"];joints,_=robot.find_joints(plan["walking"]["joint_names"],preserve_order=True)
    feet,_=robot.find_sites(("left_foot","right_foot"),preserve_order=True);head=robot.find_bodies("jaw_soft")[0][0]
    bounds=np.array(plan["environment"]["joint_limits"]);tol=np.deg2rad(plan["roll_route"]["roll"]["actual_joint_limit_tolerance_deg"])
    endpoint=replay.EndpointReadback(env,out);endpoint.rows=[None]*(start+1)
    term=env.action_manager.get_term("joint_pos");process=term.process_actions
    clock=replay.SolverClock(env,out,plan)
    rule=plan["neck_test"];neck=plan["walking"]["joint_names"].index("neck_pitch")
    def apply(raw):
        process(raw);ctl.apply(term,previous,k,action)
        if rule["first"]<=k<rule["stop"]:
            m=torch.as_tensor(action.mode==cmp.ROLLING,device=env.device)
            dest=(term._processed_actions[m,neck]+rule["offset_rad"]).clamp(*bounds[neck])
            for name in ("requested_target","projected_destination","previous_target","_processed_actions"):
                getattr(term,name)[m,neck]=dest
    def no_reset(*a,**kw):raise RuntimeError("unexpected reset")
    rows=[];beg=time.monotonic()
    with patch.object(term,"process_actions",apply),patch.object(env.sim,"step",clock.step),patch.object(cmp,"check_state",replay.recording_guard(out/"protected")),patch.object(env,"_reset_idx",no_reset):
        for k in range(start,end):
            if k in (600,660,1050):clock.select({600:4,660:2,1050:1}[k])
            previous=term.previous_target.clone();action=ctl.action(k,env.obs_buf["actor"].clone(),previous)
            if k==1125:
                ready=action.mode==cmp.COMMAND
                np.testing.assert_array_equal(ready,np.load(source/'boundary.npz')['ready'])
            _,_,done,timeout,_=env.step(action.raw)
            assert not timeout.any() and env.common_step_counter==k+1 and env._sim_step_counter==5*(k+1)
            alive &= ~cpu(done)
            endpoint.capture();assert not endpoint.first_mismatches
            frame=replay.capture(env,endpoint,alive,joints,head,feet,bounds,tol)
            assert np.isfinite(frame["qpos"]).all() and np.isfinite(frame["qvel"]).all()
            ctl.observe_roll(k+1,frame);ctl.observe_base_stand(k+1,frame)
            if not prefix:
                np.testing.assert_array_equal(action.mode==cmp.COMMAND,ready)
                # Read the real network inputs and processed actuator packet, including the first affected frame.
                if k in (1125,1326,1340,2124):
                    np.savez(out/f"readback-{k}.npz",actor_input=cpu(action.actor_input),raw=cpu(action.raw),
                             processed=cpu(term._processed_actions),motor=cpu(env.sim.data.ctrl),mode=action.mode)
                if k==1125:
                    print("RESTORE_VERIFIED",role,arm,receipt["sha256"],flush=True)
                frame.update(mode=action.mode,terminated=cpu(done),original_feet=cpu(env.scene['feet_ground_contact'].data.found).reshape(896,2,-1).any(-1),
                    actor_axes=cpu(action.actor_input[:,48:51]),actual_target=cpu(term._processed_actions))
                rows.append({name:frame[name] for name in KEEP})
                if len(rows)==100:
                    file=out/f"trace-{k+1}.npz"
                    np.savez(file,**{key:np.stack([a[key] for a in rows]) for key in KEEP})
                    rows.clear()
            if (k+1-start)%50==0 or k+1==end:
                gpu=replay.gpu_sample()
                print("SPEED",role,arm,k+1,end,round(time.monotonic()-beg,2),gpu["used_mib"],gpu["gpu_percent"],flush=True)
                assert time.monotonic()-beg<plan["composition"]["observer"]["sampling_wall_seconds"]
    if prefix:
        ready=ctl.roll_ready & (ctl.stand_reads>=ctl.commands.dwell_steps)
        entry=make_fork(env,ctl,actors,plan);path=out/"command-entry.pt";archive(entry,path)
        proof=dict(physical=entry.plant.verify(),controller_sha256=entry.expected)
        np.savez(out/"boundary.npz",eligible=upstream&ready,ready=ready,qpos=frame["qpos"],active=alive)
        result=dict(restore=proof,sha256=digest(path),source=receipt['sha256'],role=role,roll_complete=int(ctl.roll_ready.sum()),eligible=int((upstream&ready).sum()),
                    admission={n:int(ready[ids].sum()) for n,ids in plan['seven_command']['groups'].items()})
        route.write(out/"entry-file.json",result)
        print("ENTRY",role,result["roll_complete"],result["eligible"],result["admission"],flush=True)
    else:
        dump(out/"receipt.json",dict(role=role,arm=arm,snapshot_sha256=receipt["sha256"],steps=end-start,settings=settings,files={p.name:digest(p) for p in out.glob('trace-*.npz')}))

KEEP=("qpos","mode","height","quaternion","velocity","angular_velocity","foot_positions","foot_speed","original_feet","terminated","actor_axes","actual_target")
def main():
    cfg=read(CFG);plan,ledger=sources()
    assert read(ROOT/"project.json")["goal_execution"]["walk_speed_tracking"]["protocol_sha256"]==digest(CFG)
    assert cfg["seed"]==1257 and not cfg['hardware_io'] and not cfg['learning_updates']
    with setup(plan) as (env,actors):
        for role in ROLES:
            for arm in map(str.strip,sys.argv[1:]):
                assert arm=='entry' or arm in cfg['arms']
                if (RAW/role/arm/("entry-file.json" if arm=="entry" else "receipt.json")).is_file():
                    print("ALREADY_ARCHIVED",role,arm);continue
                trial(env,actors,plan,ledger,cfg,role,arm)

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
