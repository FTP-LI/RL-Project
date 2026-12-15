"""Replay the saved two-command windows and measure the coupled dynamics per solver step."""
from pathlib import Path
import fcntl,hashlib,json
from unittest.mock import patch
import numpy as np,torch
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-neck-force'
exp=root/'records/experiments'/out.name
def read(f):return json.loads(f.read_bytes())
def check(f,h):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h,f
    return f
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def log(*args):
    text=' '.join(map(str,args))
    print(text,flush=True)
    with (exp/'progress.log').open('a') as fp:fp.write(text+'\n')
    (exp/'monitor.md').write_text('# 颈部角速度与接触复查\n\n[方案](protocol.md) · [进度](progress.log)\n\n'+text+'\n')
def main():
    project=read(root/'project.json');task=project['staged_training_request']
    assert task['simulation_running'] and task['current_stage']==out.name and not task['learning_running'] and not task['deployment_authorized_now']
    node=project['goal_execution']['rise_neck_force']
    spec=read(check(root/node['protocol'],node['protocol_sha256']))
    for k,h in spec['sources'].items():check(root/k,h)
    lib=root/'records/evaluations/rise-neck-tick'
    prior=read(lib/'results.json')
    ids=prior['worlds']
    plan=read(root/'configs/experiments/rise_wait_floor.json')
    assert plan['environment']['seed']==1257 and plan['composition']['foot_friction']==1.
    ledger=read(root/plan['record']/'collection.json')
    packet=dict(seed=1257,physics_ms=4,hardware_io=False,learning_updates=0,replays=[],controls=0)
    with base.setup(plan) as (env,actors):
        ctl=base.cmp.Composition(plan,actors,env.device)
        fork=base.make_fork(env,ctl,actors,plan)
        term=env.action_manager.get_term('joint_pos')
        solve=env.sim.step
        data=env.sim.wp_data
        assert env.cfg.decimation==5 and env.step_dt==.02
        assert np.allclose(env.sim.wp_model.opt.timestep.numpy(),.004,atol=1e-9,rtol=0)
        assert np.all(base.cpu(env.sim.model.geom_friction)[:,[12,30],0]==1.)
        def no_reset(*a,**kw):raise AssertionError('unexpected reset')
        model=env.sim.mj_model
        packet['geom']={str(g):model.body(model.geom(g).bodyid[0]).name for g in (12,20,30)}
        log("GEOMS",packet['geom'])
        for case in spec['tags']:
          snap=prior['snapshots'][case]
          w=snap['world'];start=snap['clock'];branch=snap['playback']
          state=Path.home()/'XGO-Duck/rise-wait-pair'/spec['attempt']/(case+'.pt.gz')
          with np.load(check(root/plan['record']/branch/'pre-roll-standing.npz',ledger['branches'][branch]['standing_sha256'])) as z:
              bi=slice(start-100,start-98)
              raws=z['raw'][bi].copy();targets=z['actual_target'][bi].copy()
          assert raws.shape==targets.shape==(2,896,14)
          first_cmd=None
          for arm in spec['order']:
            label=case+'-'+arm
            rec=prior['arms'][label]
            with np.load(check(lib/(label+'.npz'),rec['sha256'])) as z:
                assert z['k'][:2].tolist()==[start,start+1]
                raws[:,ids]=z['target'][:2]-np.array(plan['environment']['model_home'],np.float32)
                targets[:,ids]=z['received'][:2]
                initial=z['q'][0];velocity=z['v'][0];previous=z['prev'][0]
            if first_cmd is None:first_cmd=targets[0].copy()
            assert np.argwhere(targets[0]!=first_cmd).tolist()==([[w,5]] if rec['applied'] else [])
            assert load_fork(fork,state,snap['physical_sha256'])==snap['proof']
            assert (env.common_step_counter,env._sim_step_counter)==(start,5*start)
            for key,value in [(env.sim.data.qpos,initial),(env.sim.data.qvel,velocity),(term.previous_target,previous)]:
                np.testing.assert_array_equal(base.cpu(key[ids]),value)
            rows={};done=[];recorded=[]
            def capture(tag,contacts=False):
                for key in ('qpos','qvel','qacc_warmstart','ctrl','qfrc_smooth','qfrc_actuator','qfrc_constraint','nefc','qacc','qacc_smooth'):
                    arr=getattr(data,key).numpy()[w].copy()
                    assert np.isfinite(arr).all()
                    rows[tag+'_'+key]=arr
                if contacts:
                    rows[tag+"_M"]=data.qM.numpy()[w].copy()
                    n=int(data.nacon.numpy()[0])
                    ix=np.flatnonzero(data.contact.worldid.numpy()[:n]==w)
                    for key in ('geom','pos','dist','efc_address'):
                        rows[tag+'_'+key]=getattr(data.contact,key).numpy()[ix].copy()
                    m=int(data.nefc.numpy()[w])
                    for key in ('id','type','J','D','aref','vel','force'):
                        rows[tag+'_row_'+key]=getattr(data.efc,key).numpy()[w,:m].copy()
            def tick():
                n=len(done);assert n<10
                cmd=base.cpu(term._processed_actions).copy()
                np.testing.assert_allclose(cmd,targets[n//5],atol=2e-5,rtol=0)
                if n%5==0:recorded.append(cmd)
                else:np.testing.assert_array_equal(cmd,recorded[-1])
                capture('pre'+str(n))
                solve()
                capture('post'+str(n),True)
                done.append(n)
            capture('start')
            for j in range(2):
                with patch.object(env.sim,'step',tick),patch.object(env,'_reset_idx',no_reset):
                    _,_,terminated,truncated,_=env.step(torch.as_tensor(raws[j],device=env.device))
                assert not terminated.any() and not truncated.any()
                assert (env.common_step_counter,env._sim_step_counter)==(start+1+j,5*(start+1+j))
                tag='refresh'+str(j)
                capture(tag,True)
                np.testing.assert_array_equal(rows[tag+'_qvel'],rows['post'+str(5*j+4)+'_qvel'])
                rows[tag+'_head']=np.array(bool(env.scene['head_ground_contact'].data.found[w].any().item()))
                rows[tag+'_feet']=base.cpu(env.scene['feet_ground_contact'].data.found[w]).reshape(2,-1).any(-1)
            assert len(done)==10
            sent=np.stack(recorded)
            np.testing.assert_array_equal(sent[:,ids],targets[:,ids])
            rows['received']=sent[:,w]
            dst=out/(label+'.npz')
            assert not dst.exists()
            np.savez_compressed(dst,**rows)
            packet['replays'].append(dict(tag=case,arm=arm,world=w,start=start,file=dst.name,
                sha=hashlib.sha256(dst.read_bytes()).hexdigest(),raw_sha=digest(raws),received=digest(sent),
                applied=rec['applied'],physical=snap['proof']['physical']['state_sha256']))
            packet['controls']+=2
            log('RUN',label,'neck16',float(rows['post3_qvel'][11]),'head40',int(rows['refresh1_head']),'M',rows['post0_M'].shape)
    assert packet['controls']==spec['controls']
    (out/'receipt.json').write_text(json.dumps(packet,indent=2)+'\n')
    log('CLOSED',len(packet['replays']),packet['controls'])
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
