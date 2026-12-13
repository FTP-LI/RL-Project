"""One timing change in the actor selector. Never alter the independent landing latch."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
import fcntl,sys,torch,numpy as np
import run_roll_boundary_77 as run
from run_roll_boundary_77 import ROOT,Path,digest,read,base
from run_roll_stance_amplitude import adjust as hip
STAGE="roll-timer-transfer"
SPEC=ROOT/"configs/experiments/roll_timer_transfer.json"

@contextmanager
def timing(env,arm,folder):
    assert arm in ('timer-a','timer-b')
    old=base.cmp.PolicyControl.next
    start=685
    evidence=[];audit=[];initial=None
    def select(self,step,obs,sequence):
        nonlocal initial
        k=step-1
        if k<start:return old(self,step,obs,sequence)
        # Only replace the policy phase sent to the networks. The original
        # observer continues accumulating real rotation, contact and dwell.
        if k==start:
            initial=sequence.phase==base.cmp.ROLL
            assert initial.any()
        live=initial & (sequence.phase!=base.cmp.FAILED)
        alternate=SimpleNamespace(phase=np.where(live,base.cmp.STAND_LANDING,sequence.phase),
                                  phase_changed=np.where(live,start,sequence.phase_changed))
        target,receipt=old(self,step,obs,alternate)
        assert (receipt['phase_used'][live]==base.cmp.STAND_LANDING).all()
        assert (receipt['history_reset'][live]==(k==start)).all()
        assert (receipt['bridge'][live]==(step-start<=self.p['cross_model_bridge_controls'])).all()
        assert (receipt['external_command'][live]==0).all()
        if k==start:
            assert (receipt['actor_input'][live,34:48]==0).all()
            np.savez_compressed(folder/'switch.npz',k=k,initial=initial,score=sequence.phase,
              network=receipt['phase_used'],history=receipt['history_reset'],bridge=receipt['bridge'],
              target=receipt['applied_targets'],actor_input=receipt['actor_input'])
            print('TIMER_RESET',arm,k,int(live.sum()),flush=True)
        audit.append((k,int(live.sum()),int(receipt['history_reset'].sum()),int(receipt['bridge'].sum())))
        return target,receipt
    orig=base.replay.capture
    def log(*args,**kwargs):
        f=orig(*args,**kwargs)
        k=env.common_step_counter
        if 680<=k<=815:
            evidence.append((k,*[f[n].copy() for n in fields]))
        if k==815:
            assert len(evidence)==136
            np.savez_compressed(folder/'transfer.npz',**dict(zip(('k',*fields),map(np.stack,zip(*evidence)))))
        return f
    fields=('qpos','angular_velocity','height','foot_contact','head_contact','active','joint_envelope_ok','head_penetration_m')
    with patch.object(base.replay,'capture',log),hip(env,arm,folder),patch.object(base.cmp.PolicyControl,"next",select):
        yield
    assert [v[0] for v in audit]==list(range(685,1100))
    np.savetxt(folder/'switch.csv',audit,delimiter=',',fmt='%d',header='k,active,reset,bridge',comments='')
    run.dump(folder/'transfer.json',{n:digest(folder/n) for n in ('transfer.npz','switch.npz','switch.csv','hip.npz')})
if __name__=='__main__':
    cfg=read(SPEC)
    for f,h in cfg['files'].items():assert digest(ROOT/f)==h,f
    run.CFG=SPEC;run.STAGE=STAGE;run.KEY=STAGE.replace('-','_')
    run.OUT=ROOT/'records/evaluations'/STAGE
    run.adjustment=timing
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.main(sys.argv[1],sys.argv[2:])
