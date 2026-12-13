"""One mirrored hip pitch pulse at double stance, independent of score, world and route ID."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import torch
import run_walk_speed_tracking as base
from analyze_walk_speed_tracking import ROOT,read,digest
@contextmanager
def apply_change(env,folder):
    file=ROOT/"configs/experiments/roll_stance_amplitude_candidate.json"
    assert digest(file)==read(ROOT/"project.json")["goal_execution"]["roll_stance_amplitude"]["candidate_sha256"]
    rule=read(file)
    assert digest(ROOT/'scripts/validation/candidate_roll_stance_amplitude.py')==rule["code"]
    assert (rule["offset_rad"],rule["first"],rule["trigger_stop"],rule["stop"])==(.30,650,660,664)
    plan=read(ROOT/"configs/experiments/walk_speed_route.json")
    joints=[2,11]
    assert [plan['walking']['joint_names'][j] for j in joints]==['left_hip_pitch','right_hip_pitch']
    limits=np.array(plan["environment"]["joint_limits"])[joints]
    # Late double stance showed prolonged support interruption. Use the smaller existing pulse for that group.
    assert rule["late_offset_rad"]==.15
    original=base.cmp.Composition.apply
    capture=base.replay.capture
    data=[];frame={};onset=np.full(896,-1,dtype=int)
    def remember(*args,**kwargs):
        f=capture(*args,**kwargs)
        for field in ('quaternion','foot_contact','angular_velocity'):frame[field]=f[field]
        return f
    def apply(self,term,prev,k,action):
        start,stop=rule["first"],rule["stop"]
        if start<k<=stop:np.testing.assert_allclose(base.cpu(prev[:,joints]),data[-1][3],atol=3e-5,rtol=0)
        original(self,term,prev,k,action)
        if not start<=k<stop:return
        if k<rule['trigger_stop']:
            w,x,y,z=frame['quaternion'].T
            upright=1-2*(x*x+y*y)>=np.cos(np.deg2rad(15))
            match=frame["foot_contact"].all(axis=1)&upright&(frame["angular_velocity"][:,1]>0)
            onset[match & (onset<0) & (action.mode==base.cmp.ROLLING)]=k
        # Preserve the existing roll motion through the first double-stance braking phase.
        before=base.cpu(term._processed_actions[:,joints]).copy()
        mask=(onset>=0)&(k-onset<5)&(action.mode==base.cmp.ROLLING)
        dest=before[mask]+np.array([-1,1],np.float32)*np.where(onset[mask,None]==start,rule["offset_rad"],rule["late_offset_rad"]).astype(np.float32)
        assert (dest<limits[:,1]).all() and (dest>limits[:,0]).all()
        dev=term._processed_actions.device;idx=torch.as_tensor(mask,device=dev)
        for field in ("requested_target","projected_destination","previous_target","_processed_actions"):
            for j,col in enumerate(joints):getattr(term,field)[idx,col]=torch.as_tensor(dest[:,j],device=dev)
        data.append((k,mask.copy(),before,base.cpu(term._processed_actions[:,joints]).copy()))
        steps,masks,prior,actual=map(np.stack,zip(*data))
        np.savez(folder/"hip.npz",k=steps,onset=onset,mask=masks,before=prior,actual=actual)
        print("HIP",k,int(mask.sum()),flush=True)
    with patch.object(base.replay,"capture",remember),patch.object(base.cmp.Composition,"apply",apply):yield
    assert len(data)==rule['stop']-rule['first']
