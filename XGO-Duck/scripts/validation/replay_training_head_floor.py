"""Native motor and contact diagnostic from a common planned pose with zero initial velocity."""
from dataclasses import fields
from copy import deepcopy
from mjlab.envs.mdp.actions.actions import JointPositionActionCfg
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from getup_support_credit_device import SolvedFloorLoad
from screen_getup_terminal_height_reserve import ROOT, checked, geometry


def rollout(cfg, seed, start, path, addresses, velocity, first, handoff=False, compare_actors=False, target_provider=None, physics_observer=None,contact_recorder=None):
    setup = geometry.configured(cfg)
    # Compare precomputed joint targets through the native motors, with the policy router bypassed.
    source_action = setup.actions['joint_pos']
    setup.actions['joint_pos'] = JointPositionActionCfg(**{f.name: deepcopy(getattr(source_action,f.name)) for f in fields(JointPositionActionCfg) if f.init})
    setup.scene.num_envs = 1
    for event in setup.events.values():
        if event is not None and 'pose_codes' in event.params:
            event.params['pose_codes'] = [event.params['pose_codes'][0]]
    setup.seed = seed
    env = ManagerBasedRlEnv(cfg=setup, device="cuda:0", render_mode=None)
    rows, poses = [], []
    try:
        env.reset(seed=seed)
        robot = env.scene["robot"]
        joints, names = robot.find_joints(cfg["walking"]["joint_names"], preserve_order=True)
        assert list(names) == list(cfg["walking"]["joint_names"])
        action = env.action_manager.get_term("joint_pos")
        dev = env.device
        target_tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
        # Keep the world local to the origin and reproduce the same zero-velocity start in each arm.
        initial = start.copy()
        initial[:2] = env.scene.env_origins[0,:2].cpu().numpy()
        env.sim.data.qpos[0] = target_tensor(initial)
        env.sim.data.qvel[0] = target_tensor(velocity)
        env.episode_length_buf.fill_(first-1)
        env.sim.forward()
        meter = SolvedFloorLoad(env, single_foot_minimum=.10, both_feet_minimum=.20)
        native = env.sim.step
        def measured_step(*args, **kwargs):
            result = native(*args, **kwargs)
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(dev)),sync_enter=True,sync_exit=True):
                meter.capture()
                if contact_recorder is not None:contact_recorder.capture(control,meter)
            loads = (wp.to_torch(meter.normal)[0] / meter.weight).cpu().numpy().copy()
            q = env.sim.data.qpos[0].cpu().numpy().copy()
            poses.append(q)
            rows.append([control, len(rows)+1, *loads, q[2], np.rad2deg(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1))),
                         np.max(np.abs(q[addresses] - target))])
            if physics_observer is not None:
                physics_observer(control,loads,q,rows[-1][7])
            return result
        first_ready = None
        count = 0
        if handoff:
            import onnxruntime as ort
            from collect_roll_confirmation import model_input
            actor = cfg["switch_policies"]["stand"]
            network = ort.InferenceSession(str(checked(ROOT/actor["model"],actor["model_sha256"])), providers=["CPUExecutionProvider"])
            home = target_tensor(actor["home"])
            history = torch.zeros_like(home)[None,:]
            gate = cfg["upright_transfer"]
            stance_limits = robot.data.soft_joint_pos_limits[0,joints]
        previous = None
        with patch.object(env.sim, "step", measured_step):
            for control, pose in enumerate(path, first):
                target = pose[addresses]
                if target_provider is not None and rows:
                    target=target_provider(env,cfg,control,target,addresses,rows[-1],previous,native,meter)
                t = target_tensor(target)[None, :]
                if handoff and control>=400:
                    sensed = env.obs_buf["actor"].clone()
                    gravity = sensed[0,3:6]
                    ready = (not bool(env.scene["head_ground_contact"].data.found[0].any())
                             and min(rows[-1][4:6])>=gate["min_foot_bw"]
                             and rows[-1][6]>=gate["min_height_m"] and sensed[0,:3].norm()<=gate["speed_rad_s"]
                             and -gravity[2]>=gravity.norm()*np.cos(np.deg2rad(gate["tilt_deg"])) and gravity.norm()>0)
                    count = count+1 if ready else 0
                    if first_ready is None and count>=gate["consecutive"]:
                        first_ready=control
                        if compare_actors:
                            from compare_training_standing_actors import compare
                            compare(env,cfg,seed,control,path,first,addresses,previous,native,meter,compare_actors if isinstance(compare_actors,str) else 'actor')
                    if first_ready is not None:
                        x=model_input(sensed,action._offset,home,history)
                        x[:,48:]=0.
                        raw=network.run(None,{network.get_inputs()[0].name:x.cpu().numpy()})[0]
                        history=target_tensor(raw).reshape(1,14)
                        alpha=min(1.,(control-first_ready+1)/gate["blend_controls"])
                        dest=torch.lerp(t,home+history,alpha).clamp(stance_limits[:,0],stance_limits[:,1])
                        t=previous+(dest-previous).clamp(-.04,.04)
                        target=t[0].cpu().numpy()
                previous=t.clone()
                _, _, done, timeout, _ = env.step((t-action._offset)/action._scale)
                torch.testing.assert_close(action._processed_actions, t, rtol=0, atol=1e-5)
                if (done|timeout).any():
                    break
        return np.array(rows), np.array(poses), float(env.step_dt) / setup.decimation, first_ready
    finally:
        env.close()


def main(seed, entry=False, compare_stand=False, compare_actors=False):
    root = ROOT / "records/reports"
    registry = json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    trial = registry["getup_dwell_timing"]
    cfg = json.loads(checked(ROOT/trial["protocol"],trial["protocol_sha256"]).read_bytes())
    source = registry[f"nominal_low_friction_roll_multi_entry_bank_s{seed}"]
    addresses = json.loads(checked(ROOT/source["collection"],source["collection_sha256"]).read_bytes())["qpos_joint_addresses"]
    paths = []
    for folder in ("getup-training-rearward-screen","getup-training-floor-zero-screen"):
        with np.load(root/folder/f"seed-{seed}.npz") as packed:
            paths.append(packed["planned_qpos"])
    np.testing.assert_allclose(paths[0][0],paths[1][0],atol=1e-7,rtol=0)
    velocity = np.zeros(len(paths[0][0])-1)
    first = 375
    if entry:
        example = root/"getup-training-entry-screen"/f"seed-{seed}-example"
        w = json.loads(example.with_suffix(".json").read_bytes())["world"]
        with np.load(example.with_suffix(".npz")) as archive:
            prefix = archive["planned_qpos"]
        file = checked(ROOT/source["collection"], source["collection_sha256"])
        capture = json.loads(file.read_bytes())
        part = next(p for p in capture["chunks"] if p["first"] <= 175 <= p["last"])
        with np.load(checked(file.parent/part["file"],part["sha256"])) as states:
            index=175-part["first"]
            np.testing.assert_allclose(prefix[0],states["qpos"][index,w],atol=1e-7,rtol=0)
            velocity=states["qvel"][index,w].copy()
        first = 175
        assert len(prefix)<=200
        paths=[np.vstack((prefix, np.repeat(prefix[-1:],200-len(prefix),axis=0),tail)) for tail in paths]
    if compare_stand:
        assert entry
        paths=[np.vstack((v,np.repeat(v[-1:],551-first-len(v),axis=0))) for v in paths]
    out = root/("getup-training-standing-actors" if compare_actors else "getup-training-standing-transfer" if compare_stand else "getup-training-floor-entry-dynamics" if entry else "getup-training-floor-dynamics")
    out.mkdir(exist_ok=True)
    result = {}
    for name, path in zip(("original","original-repeat","stand-transfer" if compare_stand else "floor-zero"),(paths[0],paths[0],paths[0] if compare_stand else paths[1])):
        if compare_actors and name!="stand-transfer":
            continue
        data, poses, dt, entered = rollout(cfg, seed, paths[0][0], path, addresses, velocity, first, name=='stand-transfer',compare_actors)
        if compare_actors:
            assert entered is not None
            return
        np.savez_compressed(out/f'seed-{seed}-{name}.npz',qpos=poses)
        assert np.isfinite(data).all() and dt>0
        np.savetxt(out/f"seed-{seed}-{name}.csv",data,delimiter=",",header="control,physics_step,body_bw,head_bw,left_bw,right_bw,height_m,tilt_deg,max_joint_error_rad",comments="")
        if name=="original": reference=data
        if name=="original-repeat":
            assert data.shape==reference.shape
            result["repeat_max_abs_by_column"]=np.max(abs(data-reference),axis=0).tolist()
        result[name]=dict(steps=len(data),physics_dt=dt,first_stand_command=entered,head_loaded_ms=float((data[:,3]>.01).sum()*dt*1000),
                          bilateral_head_free_ms=float(((data[:,3]<=.01)&(data[:,4:6].min(axis=1)>=.1)).sum()*dt*1000),
                          end_tilt_deg=float(data[-1,7]))
        print(seed,name,result[name],flush=True)
    (out/f"seed-{seed}.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=(1262,1263))
    parser.add_argument("--from-entry",action="store_true")
    parser.add_argument('--compare-stand',action='store_true')
    parser.add_argument('--compare-actors',action='store_true')
    parser.add_argument('--compare-blend',action='store_true')
    parser.add_argument('--compare-history',action='store_true')
    parser.add_argument('--record-motor',action='store_true')
    args=parser.parse_args()
    variant="motor" if args.record_motor else "history" if args.compare_history else "blend" if args.compare_blend else args.compare_actors
    main(args.seed,args.from_entry or variant,args.compare_stand or variant,variant)
