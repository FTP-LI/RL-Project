"""Generate a new recovery trajectory at a control boundary with the native motors still running."""
import argparse
import hashlib
import json
import numpy as np

from plan_measured_getup_path import plan
from replay_training_head_floor import rollout
from screen_getup_terminal_height_reserve import ROOT, checked, geometry


def main(seed, integral=False, continuity=False, standing_ankle=False, first_supported=False):
    reports=ROOT/"records/reports"
    folder=reports/("getup-training-first-supported" if first_supported else "getup-training-standing-ankle" if standing_ankle else "getup-measured-entry-continuity" if continuity else "getup-measured-path-integral" if integral else "getup-measured-path-dynamics")
    folder.mkdir(exist_ok=True)
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    bank=node[f"nominal_low_friction_roll_multi_entry_bank_s{seed}"]
    file=checked(ROOT/bank["collection"],bank["collection_sha256"])
    collection=json.loads(file.read_bytes())
    part=next(z for z in collection["chunks"] if z["first"]<=175<=z["last"])
    sample=reports/"getup-training-entry-screen"/f"seed-{seed}-example"
    w=json.loads(sample.with_suffix(".json").read_bytes())["world"]
    with np.load(checked(file.parent/part["file"],part["sha256"])) as z:
        i=175-part["first"]
        start=z["qpos"][i,w].copy();velocity=z["qvel"][i,w].copy()
        assert z["mode"][i,w]==0
    with np.load(sample.with_suffix(".npz")) as z:base=z["planned_qpos"]
    with np.load(reports/"getup-training-rearward-screen"/f"seed-{seed}.npz") as z:tail=z["planned_qpos"]
    nominal=np.vstack((base,np.repeat(base[-1:],200-len(base),axis=0),tail))
    nominal=np.vstack((nominal,np.repeat(nominal[-1:],376-len(nominal),axis=0)))
    trial=node["getup_dwell_timing"]
    cfg=json.loads(checked(ROOT/trial["protocol"],trial["protocol_sha256"]).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    selected=None
    details=[]
    begin=None
    comparison=None
    def choose(env,config,k,original,addr,last,previous,native,meter):
        nonlocal selected,begin,comparison
        if selected is None and k<=190:
            pose=env.sim.data.qpos[0].cpu().numpy().copy()
            loads=np.array(last[3:6])
            assert last[0]==k-1
            proposed,receipt=plan(model,config,pose,loads,0)
            receipt.update(control=k,last_solve_control=int(last[0]),head_left_right_bw=loads.tolist())
            details.append(receipt)
            if proposed is not None:
                np.testing.assert_allclose(proposed[0],pose,atol=1e-7,rtol=0)
                selected,begin=proposed,k
                np.savez_compressed(folder/f"seed-{seed}-plan.npz",planned_qpos=proposed,starting_qpos=pose,
                                    starting_qvel=env.sim.data.qvel[0].cpu().numpy().copy())
        if selected is None:return original
        if continuity and comparison is None:
            from compare_measured_entry_continuity import compare
            comparison=compare(env,seed,k,selected,addr,previous,native,meter,folder)
        if (integral or standing_ankle or first_supported) and comparison is None:
            local=175+k-begin
            if 300<=local<=335:
                joint=selected[:,addr]
                plateau=joint[local-175-5:335-175]
                settled=(abs(plateau-plateau[-1]).max()<1e-7 and min(last[4:6])>=.1
                         and float(env.sim.data.qvel[0,np.asarray(addr)-1].abs().max())<=.10)
                if settled or local==335:
                    if first_supported:
                        from compare_first_supported_sample import compare
                        comparison=compare(env,config,model,seed,k,begin,selected,335-local,addr,last,previous,native,meter,folder)
                    else:
                        from compare_measured_getup_integral import compare
                        comparison=compare(env,config,model,seed,k,begin,selected,335-local,addr,last,previous,native,meter,folder,standing_ankle=standing_ankle)
        return selected[min(k-begin,len(selected)-1),addr]
    rows,poses,dt,_=rollout(cfg,seed,start,nominal,collection["qpos_joint_addresses"],velocity,175,target_provider=choose)
    np.savez_compressed(folder/f"seed-{seed}-native.npz",measurements=rows,qpos=poses)
    assert rows[-1,0]==550 and dt==.004
    output=dict(seed=seed,training_world=w,entry_control=begin,attempts=details,physics_dt=dt,physics_samples=len(rows),
                comparison=comparison,end_tilt_deg=float(rows[-1,7]),source_collection_sha256=bank["collection_sha256"],
                source_protocol_sha256=trial["protocol_sha256"],learning_updates=0,hardware_io=False)
    (folder/f"seed-{seed}.json").write_text(json.dumps(output,indent=2))
    print(seed,begin,rows[-1,7],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int,choices=(1262,1263))
    p.add_argument("--integral",action="store_true")
    p.add_argument("--continuity",action="store_true")
    p.add_argument("--standing-ankle",action="store_true")
    p.add_argument("--first-supported",action="store_true")
    args=p.parse_args()
    if sum((args.integral,args.continuity,args.standing_ankle,args.first_supported))>1:p.error("choose one comparison")
    main(args.seed,args.integral,args.continuity,args.standing_ankle,args.first_supported)
