"""Whole-route development check with the frozen hip rule and separately verified command mapping."""
from pathlib import Path
from unittest.mock import patch
import fcntl
import numpy as np
import torch
import run_walk_speed_route as prior
from trigger_walk_stance_route import trigger
from analyze_walk_speed_tracking import ROOT,read,digest,ROLES

dev=prior.dev
STAGE="walk-stance-route"
KEY=STAGE.replace("-","_")
PLAN=ROOT/"configs/experiments"/(KEY+".json")
REPORT=ROOT/"records/reports"/STAGE
speed=REPORT.parent/"walk-speed-retest"/"decision.json"
adjusted=REPORT.parent/"turn-left-instant"/"cap-decision.json"

def freeze():
    project=dev.read(dev.PROJECT);g=project["goal_execution"];s=project["staged_training_request"]
    assert not s['learning_running'] and not s['simulation_running'] and not s['deployment_authorized_now']
    assert not PLAN.exists() and KEY not in g
    assert digest(speed)==g["walk_speed_retest"]["decision_sha256"] and not read(speed)["passed"]
    assert digest(adjusted)==g["turn_left_instant"]["decision_sha256"] and read(adjusted)["passed"]
    for role in ROLES:
        assert read(adjusted)["results"][role]["passed"] and all(x['passed'] for n,x in read(speed)["results"][role].items() if n!="combined")
    assert 325 in read(adjusted)["results"]["selected-first"]["affected"]
    cfg=dev.read(prior.PLAN,g[prior.KEY]["protocol_sha256"])
    assert cfg['environment']['seed']==1257 and cfg['composition']['foot_friction']==.8
    assert cfg["forward_input_route"]["internal_input_m_s"]==.135 and cfg['speed_trial']['lateral_magnitude']==.28
    assert cfg['seven_command']['minimum_overall']==852 and set(cfg['seven_command']['minimum_by_command'].values())=={122}
    assert cfg["roll_route"]["roll"]["criteria"]["hold_seconds"]==2
    spec=ROOT/"configs/experiments/roll_stance_amplitude_candidate.json"
    assert digest(spec)==g["roll_stance_amplitude"]["candidate_sha256"]
    for f in [speed,adjusted,spec,Path(__file__).resolve(),Path(__file__).with_name("trigger_walk_stance_route.py"),
              Path(__file__).with_name("verify_walk_stance_route.py"),ROOT/"records/experiments"/STAGE/"protocol.md"]:
        cfg["references"][dev.rel(f)]=dev.sha(f)
    cfg.update(stage=STAGE,record="records/evaluations/"+STAGE,independent_seed_reserved=None)
    cfg["environment"]["run_id"]=STAGE
    cfg["landing_hip"]=read(spec)
    cfg["turn_limit"]=dict(first=1175,limit=.8,command="turn-left",paired=digest(adjusted))
    REPORT.mkdir(exist_ok=True,parents=True);dev.write(PLAN,cfg)
    g[KEY]=dict(status="sample-ready",run_id=STAGE,protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN),development_seed=1257,
                hardware_io=False,learning_updates=0,adopted=False)
    s.update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True,current_protocol_execution="sample-ready")
    g.update(current_phase=STAGE,current_protocol=dev.rel(PLAN),current_protocol_execution="sample-ready")
    project.update(current_phase=STAGE)
    dev.write(dev.PROJECT,project)
    print("FROZEN",dev.sha(PLAN),flush=True)

def collect(env,plan,actors,folder,observer,watch,ledger):
    joints=[2,11];bounds=np.array(plan["environment"]["joint_limits"])[joints]
    assert [plan['walking']['joint_names'][j] for j in joints]==['left_hip_pitch','right_hip_pitch']
    records={role:[] for role in ROLES}
    class TimedHip(dev.release.recorder.Composition):
        def observe_roll(self,control,frame):
            if 650<=control<664:
                self.measured=(control,frame['quaternion'].copy(),frame['foot_contact'].copy(),frame['angular_velocity'][:,1].copy())
            return super().observe_roll(control,frame)
        def apply(self,term,previous,k,action):
            super().apply(term,previous,k,action)
            if not 650<=k<664:return
            role=self.saved_role
            if k==650:self.onset=np.full(896,-1,dtype=int)
            idx,q,contact,omega=self.measured
            assert k==idx
            if k>650:np.testing.assert_allclose(previous[:,joints].detach().cpu().numpy(),records[role][-1][3],atol=3e-5,rtol=0)
            use,delta=trigger(self.onset,k,q,contact,omega,action.mode==prior.controller.ROLLING)
            before=term._processed_actions[:,joints].detach().cpu().numpy().copy()
            new=before[use]+delta
            assert (new<bounds[:,1]).all() and (new>bounds[:,0]).all()
            m=torch.as_tensor(use,device=env.device)
            for name in ("requested_target","projected_destination","previous_target","_processed_actions"):
                for j,col in enumerate(joints):getattr(term,name)[m,col]=torch.as_tensor(new[:,j],device=env.device)
            actual=term._processed_actions[:,joints].detach().cpu().numpy().copy()
            expected=before.copy();expected[use]+=delta
            np.testing.assert_array_equal(actual,expected)
            records[role].append((k,use,before,actual))
            ticks,masks,requested,readback=map(np.stack,zip(*records[role]))
            np.savez(folder/role/'hip.npz',k=ticks,mask=masks,before=requested,actual=readback,onset=self.onset)
            print("HIP",role,k,int(use.sum()),flush=True)
    # Match the new, separately accepted command branch. The prior unbounded branch stays archived.
    caps={role:[] for role in ROLES}
    current=[None]
    class BoundedLeft(prior.controller.SevenCommandTurnFeedbackController):
        def advance(self,k,sensed):
            x,bridge=super().advance(k,sensed)
            if k>=1175:
                ids=plan["seven_command"]["groups"]["turn-left"]
                before=x[ids,50].clone()
                use=(self.mode[ids]==prior.controller.COMMAND)&(before>.8)
                x[ids,50]=torch.where(use,.8,before)
                caps[current[0]].append(torch.stack((before,x[ids,50],use.float()),dim=1))
            return x,bridge
    class Branch(TimedHip):
        def action(self,k,sensed,previous):
            if k>=1175:current[0]=self.saved_role
            return super().action(k,sensed,previous)
    with patch.object(dev.release.recorder,"Composition",Branch),patch.object(prior.controller,"SevenCommandTurnFeedbackController",BoundedLeft):
        prior.collect(env,plan,actors,folder,observer,watch,ledger)
    for role,branch in ledger["branches"].items():
        assert [v[0] for v in records[role]]==list(range(650,664))
        branch['hip_sha256']=digest(folder/role/'hip.npz')
        if branch['controls']==2125:
            data=torch.stack(caps[role]).cpu().numpy()
            assert data.shape==(950,128,3)
            assert np.array_equal(data[:,:,0]!=data[:,:,1],data[:,:,2].astype(bool))
            np.savez_compressed(folder/role/"yaw-limit.npz",data=data)
            branch['turn_limit_sha256']=digest(folder/role/"yaw-limit.npz")

def score():
    with patch.multiple(prior,KEY=KEY,REPORT=REPORT):
        prior.score()
    p=dev.read(dev.PROJECT);node=p['goal_execution'][KEY]
    decision=dev.read(ROOT/node["decision"],node["decision_sha256"])
    base,trial=[decision['comparison'][k]["poses"] for k in ("original","trial")]
    by_pose={}
    for basis in ("requested","actual"):
        by_pose[basis]={}
        for label,(good,n) in base[basis].items():
            new,count=trial[basis][label]
            by_pose[basis][label]=bool(count>0 and good*count<=new*n and 100*new>=95*count)
    decision["posture_retention"]=by_pose
    decision["route_passed"]=decision["retained"] and all(all(z.values()) for z in by_pose.values())
    dest=REPORT/"joint-decision.json"
    dev.write(dest,decision)
    node.update(gate=dev.rel(dest),gate_sha256=dev.sha(dest),route_passed=decision["route_passed"])
    dev.write(dev.PROJECT,p)
    print("POSTURES",by_pose,"ROUTE",decision["route_passed"],flush=True)

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not PLAN.exists():freeze()
        state=dev.read(dev.PROJECT)["goal_execution"][KEY]
        cfg=dev.read(PLAN,state["protocol_sha256"])
        assert read(adjusted)["passed"] and cfg["references"][dev.rel(adjusted)]==digest(adjusted)
        assert cfg["references"][dev.rel(speed)]==digest(speed)
        assert not cfg["hardware_io"] and not cfg["learning_updates"]
        driver=prior.previous.origin.online.previous.live.neck
        with patch.multiple(driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,collect=collect),patch.object(dev.reference,"score",score):
            driver.main()
