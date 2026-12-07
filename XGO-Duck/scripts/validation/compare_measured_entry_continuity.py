"""Check one rate limiter at measured-path handoff, restoring the entire native state for every arm."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import warp as wp

from getup_release_scene_state import SceneReleaseSnapshot


def compare(env,seed,k,path,addresses,previous,native,meter,folder):
    state=SimpleNamespace(previous=previous.clone())
    snapshot=SceneReleaseSnapshot(env,state,2*1024**3)
    proof=snapshot.verify()
    term=env.action_manager.get_term("joint_pos")
    result={}
    joint_path=torch.as_tensor(path[:,addresses],device=env.device,dtype=previous.dtype)
    for arm in ("original-first","original-repeat","limit-entry"):
        assert snapshot.restore()==proof
        rows=[];poses=[];changes=[];increments=[]
        def observe(*args,**kwargs):
            out=native(*args,**kwargs)
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                meter.capture()
            loads=(wp.to_torch(meter.normal)[0]/meter.weight).cpu().numpy()
            q=env.sim.data.qpos[0].cpu().numpy().copy()
            tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))
            rows.append([control,*loads,q[2],tilt]);poses.append(q)
            return out
        with patch.object(env.sim,"step",observe):
            for control in range(k,551):
                target=joint_path[min(control-k,len(path)-1)][None,:]
                sent=state.previous+(target-state.previous).clamp(-.04,.04) if arm=="limit-entry" else target
                changes.append(float((target-sent).abs().max()))
                increments.append(float((sent-state.previous).abs().max()))
                _,_,done,timeout,_=env.step((sent-term._offset)/term._scale)
                torch.testing.assert_close(term._processed_actions,sent,rtol=0,atol=1e-5)
                assert not (done|timeout).any()
                state.previous=sent.clone()
        a=np.array(rows)
        if arm=="limit-entry":assert max(increments)<.040001
        np.savez_compressed(folder/f"seed-{seed}-{arm}.npz",measurements=a,qpos=poses,target_change_rad=changes,increments_rad=increments)
        result[arm]=dict(max_target_increment_rad=max(increments),changed_controls=int((np.asarray(changes)>1e-5).sum()),
                         end_tilt_deg=float(a[-1,-1]),samples=len(a))
        print(seed,arm,result[arm],flush=True)
    assert snapshot.restore()==proof
    return dict(fork_control=k,fork=proof,arms=result)
