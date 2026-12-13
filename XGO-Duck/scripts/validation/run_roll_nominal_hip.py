"""Reuse all original restore, contact, scoring and timing checks. Test only the early right hip pitch target."""
from contextlib import contextmanager
from unittest.mock import patch
import fcntl
import numpy as np
import torch
import run_roll_boundary_77 as run
from run_roll_boundary_77 import ROOT,Path,digest,read,dump

KEY='roll_nominal_hip'
STAGE=KEY.replace('_','-')
SPEC=ROOT/'configs/experiments'/(KEY+'.json')


@contextmanager
def observe(env,arm,folder):
    record=run.ContactClock.read_contacts
    ids=cfg['sites']
    tick=0
    rows=[]
    raw=env.sim.wp_data
    def read_force(self):
        nonlocal tick
        counts,normal=record(self)
        tick+=1
        if 399<=tick<=940:
            rows.append((counts.astype(np.int16),(normal/self.weight).astype(np.float32),
                         raw.qpos.numpy()[ids].copy(),raw.qvel.numpy()[ids].copy(),raw.ctrl.numpy()[ids].copy()))
        if tick==940:
            n,F,q,v,c=map(np.stack,zip(*rows))
            assert n.shape==F.shape==(542,896,4) and all(np.isfinite(x).all() for x in (F,q,v,c))
            np.savez_compressed(folder/'support.npz',counts=n,force=F,qpos=q,qvel=v,ctrl=c,ms=np.arange(399,941),ids=ids)
            print('SUPPORT',arm,tick,digest(folder/'support.npz'),flush=True)
        return counts,normal
    original=run.base.cmp.Composition.apply
    history=[]
    j=11
    assert plan['walking']['joint_names'][j]=='right_hip_pitch'
    lo,hi=plan['environment']['joint_limits'][j]
    def apply(self,term,prev,k,action):
        if 618<=k<=621:
            np.testing.assert_allclose(run.base.cpu(prev[:,j]),history[-1][-1],atol=3e-5,rtol=0)
        original(self,term,prev,k,action)
        if not 617<=k<621:
            return
        # Test whether a slightly larger right hip angle shortens later weak support.
        # Keep the same 4-control pulse for the entire rolling population.
        mask=action.mode==run.base.cmp.ROLLING
        before=run.base.cpu(term._processed_actions[:,j]).copy()
        target=before[mask]+cfg['offset_rad']
        assert (target>lo).all() and (target<hi).all()
        device=term._processed_actions.device
        idx=torch.as_tensor(mask,device=device)
        for field in ('requested_target','projected_destination','previous_target','_processed_actions'):
            getattr(term,field)[idx,j]=torch.as_tensor(target,device=device)
        after=run.base.cpu(term._processed_actions[:,j]).copy()
        np.testing.assert_allclose(after-before,mask*cfg['offset_rad'],atol=2e-7,rtol=0)
        history.append((k,mask.copy(),before,after))
        np.savez(folder/'hip.npz',**dict(zip(['k','mask','before','after'],map(np.stack,zip(*history)))))
        print('HIP',arm,k,mask.sum(),flush=True)
    with patch.object(run.ContactClock,'read_contacts',read_force),patch.object(run.base.cmp.Composition,'apply',apply):
        yield
    assert len(history)==4
    assert tick==1600


if __name__=='__main__':
    cfg=read(SPEC)
    for f,h in cfg['source_hashes'].items():
        assert digest(ROOT/f)==h,f
    assert cfg['source']=='accepted_route_nominal' and cfg['arms']==['candidate-a','candidate-b']
    g=read(ROOT/'project.json')['goal_execution']
    plan=read(ROOT/g[cfg['source']]['protocol'])
    assert plan['composition']['foot_friction']==1. and cfg['sites']==[85,140,450,649]
    run.CFG=SPEC
    run.STAGE=STAGE
    run.KEY=KEY
    run.OUT=ROOT/'records/evaluations'/STAGE
    run.adjustment=observe
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.main(cfg['role'],cfg['arms'])
    print('ARCHIVED',STAGE,flush=True)
