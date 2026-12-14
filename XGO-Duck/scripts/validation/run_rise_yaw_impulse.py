"""Instrument the unchanged paired yaw test with a solved-contact recorder."""
from contextlib import contextmanager
import run_rise_yaw_fork as y
from run_rise_yaw_fork import torch,wp,np,Path,patch,fcntl,SolvedFloorLoad
from getup_floor_wrench_trace import hook

setup=y.base.setup

@contextmanager
def recording(plan):
    with setup(plan) as (env,actors):
        sim=env.sim
        dt=sim.mj_model.opt.timestep
        assert abs(dt-.004)<1e-8
        meter=SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
        rows={};states=[]
        sample=hook(env,None,rows,window=(388,438))
        step=sim.step
        def measure(*args,**kwargs):
            idx=len(states)
            role=('wait-a','wait-b','limit')[idx//250]
            k=388+idx%250//5
            states.append((sim.data.qpos[677].clone(),sim.data.qvel[677].clone()))
            result=step(*args,**kwargs)
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                meter.capture()
            sample(role,k,meter,dt)
            return result
        with patch.object(sim,'step',measure):
            yield env,actors
        meter.check()
        assert len(states)==750
        q,v=(torch.stack(x).cpu().numpy().reshape(3,250,-1) for x in zip(*states))
        data={}
        for role,items in rows.items():
            k,*cols=zip(*items)
            np.testing.assert_array_equal(k,np.repeat(np.arange(388,438),5))
            from getup_floor_wrench_trace import WORLDS
            for field,col in zip(('count','contacts','com','rot','normal'),cols):
                data.setdefault(field,[]).append(torch.stack(col)[:,WORLDS.index(677)].cpu().numpy())
        assert list(rows)==['wait-a','wait-b','limit']
        assert np.max(data['count'])<=64
        np.savez_compressed(y.out/'solved.npz',q=q,v=v,dt=dt,weight=meter.weight,**data)
        y.report('RECORDED',len(states),dt,'solver steps for 677')

if __name__=='__main__':
    y.STAGE='rise-yaw-impulse'
    y.out=y.ROOT/'records/evaluations'/y.STAGE
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode(),patch.object(y.base,'setup',recording):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        y.main()
