"""At the first load-qualified handoff, change only the locked standing actor and its native coordinates."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json

import numpy as np
import onnxruntime as ort
import torch
import warp as wp
from collect_roll_confirmation import model_input
from getup_release_scene_state import SceneReleaseSnapshot
from screen_getup_terminal_height_reserve import ROOT,checked


def compare(env,cfg,seed,step,path,first,addresses,previous,native,meter,variant='actor'):
    out=ROOT/"records/reports"/{"blend":"getup-training-standing-blend","history":"getup-training-standing-history","motor":"getup-training-standing-motor","actor":"getup-training-standing-actors"}[variant]
    out.mkdir(exist_ok=True)
    holder=SimpleNamespace(previous=previous.clone(),history=torch.zeros_like(previous),previous_features=None)
    fork=SceneReleaseSnapshot(env,holder,2*1024**3)
    receipt=fork.verify()
    runs={}
    processed=env.action_manager.get_term("joint_pos")
    robot=env.scene["robot"]
    joints,names=robot.find_joints(cfg["walking"]["joint_names"],preserve_order=True)
    limits=robot.data.soft_joint_pos_limits[0,joints]
    for name,key in (("trained-first","stand-and-base"),("trained-repeat","stand-and-base"),({"blend":"twelve-control","history":"previous-target","motor":"twelve-control","actor":"official"}[variant],"forward-official" if variant=="actor" else "stand-and-base")):
        assert fork.restore()==receipt
        actor=cfg["models"][key]
        model=checked(ROOT/actor["model"],actor["model_sha256"])
        session=ort.InferenceSession(str(model),providers=["CPUExecutionProvider"])
        home=torch.as_tensor(cfg["policy_home"][key],device=env.device,dtype=torch.float32)
        if name=='previous-target':
            holder.history=holder.previous-home
        rows=[];positions=[];targets=[];requests=[];motor=[]
        if variant=="motor":
            model_native=env.sim.mj_model
            ids=[model_native.joint("robot/"+joint).id for joint in names]
            dofs=model_native.jnt_dofadr[ids]
            actuators=[np.flatnonzero(model_native.actuator_trnid[:,0]==joint_id).item() for joint_id in ids]
            assert all(model_native.jnt_qposadr[ids]==addresses)

        blend_controls=12 if name=="twelve-control" else cfg["upright_transfer"]["blend_controls"]
        def measure(*args,**kwargs):
            result=native(*args,**kwargs)
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                meter.capture()
            load=(wp.to_torch(meter.normal)[0]/meter.weight).cpu().numpy()
            q=env.sim.data.qpos[0].cpu().numpy().copy()
            tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))
            if variant=="motor":
                motor.append(np.stack([values[0,idx].cpu().numpy().copy() for values,idx in (
                    (env.sim.data.qvel,dofs),(env.sim.data.qacc,dofs),(env.sim.data.qfrc_constraint,dofs),
                    (env.sim.data.qfrc_actuator,dofs),(env.sim.data.qfrc_bias,dofs),
                    (env.sim.data.ctrl,actuators),(env.sim.data.actuator_force,actuators))]))
            rows.append([k,*load,q[2],tilt])
            positions.append(q)
            return result
        with patch.object(env.sim,"step",measure):
            for k in range(step,551):
                obs=model_input(env.obs_buf["actor"],processed._offset,home,holder.history)
                obs[:,48:]=0.
                raw=session.run(None,{session.get_inputs()[0].name:obs.cpu().numpy()})[0]
                holder.history=torch.as_tensor(raw,device=env.device).reshape(1,14)
                nominal=torch.as_tensor(path[k-first,addresses],dtype=torch.float32,device=env.device)[None,:]
                alpha=min(1.,(k-step+1)/blend_controls)
                destination=torch.lerp(nominal,home+holder.history,alpha).clamp(limits[:,0],limits[:,1])
                target=holder.previous+(destination-holder.previous).clamp(-.04,.04)
                targets.append(target[0].cpu().numpy().copy())
                requests.append((home+holder.history)[0].cpu().numpy().copy())
                _,_,done,timeout,_=env.step((target-processed._offset)/processed._scale)
                torch.testing.assert_close(processed._processed_actions,target,atol=1e-5,rtol=0)
                assert not (done|timeout).any()
                holder.previous=target.clone()
        a=np.asarray(rows)
        np.savetxt(out/f"seed-{seed}-{name}.csv",a,delimiter=",",comments="",header="control,body_bw,head_bw,left_bw,right_bw,height_m,tilt_deg")
        np.savez_compressed(out/f"seed-{seed}-{name}.npz",qpos=np.asarray(positions),delivered_rad=targets,actor_requested_rad=requests)
        if motor:
            np.savez_compressed(out/f"seed-{seed}-{name}-motor.npz",values=motor,names=names,
                                channels=["velocity","acceleration","constraint","actuator_joint","bias","ctrl","actuator_force"],
                                force_range=model_native.actuator_forcerange[actuators],force_limited=model_native.actuator_forcelimited[actuators])
        runs[name]=dict(blend_controls=blend_controls,sha256=actor["model_sha256"],physics_samples=len(a),end_tilt_deg=float(a[-1,-1]),head_loaded_samples=int((a[:,2]>.01).sum()))
        print("matched actor",seed,step,name,runs[name],flush=True)
    assert fork.restore()==receipt
    (out/f"seed-{seed}.json").write_text(json.dumps(dict(first_stand_command=step,restore=receipt,runs=runs),indent=2))
