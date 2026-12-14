"""Counterbalanced fixed-command support repeatability test. No policy update or hardware IO."""
from pathlib import Path
import fcntl,hashlib,json
from unittest.mock import patch
import numpy as np,torch,warp as wp
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork
from getup_support_credit_device import SolvedFloorLoad
root=Path(__file__).resolve().parents[2]
out=root/'records/evaluations/rise-shift-repeat'
exp=root/'records/experiments'/out.name
def read(p):return json.loads(p.read_bytes())
def check(p,h):
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,p
    return p
def progress(msg):
    print(msg,flush=True)
    (exp/'monitor.md').write_text('# 交替顺序复查\n\n'+msg+'\n\n[查看已记录步骤](run.log) · [复查方案](protocol.md)\n')
def main():
    project=read(root/'project.json')
    task=project['staged_training_request']
    assert task['simulation_running'] and task['current_stage']==out.name and not task['learning_running'] and not task['deployment_authorized_now']
    node=project['goal_execution']['rise_shift_repeat']
    spec=read(check(root/node['protocol'],node['protocol_sha256']))
    for k,h in spec['source'].items():check(root/k,h)
    plan=read(root/'configs/experiments/rise_pitch_only.json')
    folder=root/plan['record'];ledger=read(folder/'collection.json')
    proof=read(folder/'decision.json')
    assert proof['control']==342 and plan['environment']['seed']==1257 and plan['composition']['foot_friction']==1.
    role=spec['role'];fixed=spec['fixed']
    f=check(folder/role/'pre-roll-standing.npz',ledger['branches'][role]['standing_sha256'])
    with np.load(f) as z:
        raw,target=z['raw'][242:268],z['actual_target'][242:268]
    with np.load(root/'records/reports/rise-pitch-only/pairs.npz') as z:archive=dict(z)
    focus=archive['worlds'].tolist()
    np.testing.assert_array_equal(target[:,focus],archive['target'][0,::5])
    assert len(target)==spec['steps']==26
    with base.setup(plan) as (env,actors):
        ctl=base.cmp.Composition(plan,actors,env.device)
        fork=base.make_fork(env,ctl,actors,plan)
        term=env.action_manager.get_term('joint_pos')
        process=term.process_actions;solve=env.sim.step
        data=env.sim.wp_data
        path=Path.home()/'XGO-Duck/rise-pitch-memory/physical.pt.gz'
        got=load_fork(fork,path,proof['sha256'])
        assert got==proof['proof']
        assert env.cfg.decimation==5 and env.step_dt==.02 and env.num_envs==896
        assert np.allclose(env.sim.wp_model.opt.timestep.numpy(),spec['dt'],atol=1e-9,rtol=0)
        assert np.all(base.cpu(env.sim.model.geom_friction)[:,[12,30],0]==1.)
        meter=SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.2)
        cone=int(env.sim.wp_model.opt.cone);kind=meter.kinds.numpy()
        print('RESTORE_CONFIRMED',got['physical']['state_sha256'],cone,meter.weight,flush=True)
        def cpu(x):return wp.to_torch(x)
        def grab(x,ids):return cpu(x)[ids].cpu().numpy().copy()
        def no_reset(*args,**kw):raise AssertionError('Unexpected reset')
        assert meter.floor==0 and env.sim.mj_model.geom_pos[0,2]==0
        origin=np.round(grab(data.qpos,fixed)[:,:2])
        def shift(pose,ids,variant):
            y=pose.copy()
            offsets=origin[[fixed.index(w) for w in ids]]*np.array(['x' in variant,'y' in variant],dtype=pose.dtype)
            y[:,:2]-=offsets
            np.testing.assert_array_equal(y[:,:2].astype(float)+offsets.astype(float),pose[:,:2].astype(float))
            assert np.array_equal(y[:,2:],pose[:,2:])
            return y
        (out/'offsets.json').write_text(json.dumps(dict(worlds=fixed,origin=origin.tolist())))
        order=sum(spec['order'],[])
        assert len(order)==16
        ids=torch.as_tensor(fixed,device=env.device)
        stamp=[]
        for trial,loc in enumerate(order):
            if trial:assert fork.restore()==got
            rep=f'{trial:02d}-{loc}'
            stamp.append(got)
            loads=[];targets=[];initial=[]
            assert (env.common_step_counter,env._sim_step_counter)==(342,1710)
            hits=[];frames=[];poses=[];rates=[];cmd=[];af=[];cf=[]
            np.testing.assert_array_equal(grab(data.qpos,focus),archive['pre_qpos'][0,0])
            np.testing.assert_array_equal(grab(data.qvel,focus),archive['pre_qvel'][0,0])
            shifted=shift(grab(data.qpos,fixed),fixed,'xy' if loc=='xy' else '')
            cpu(data.qpos)[fixed]=torch.as_tensor(shifted,device=env.device)
            torch.cuda.synchronize()
            np.testing.assert_array_equal(grab(data.qpos,fixed),shifted)
            def recorded(action):
                process(action)
                dest=torch.as_tensor(target[k],device=env.device)
                term._processed_actions.copy_(dest);term.previous_target.copy_(dest)
            def tick():
                assert len(loads)//5==k
                targets.append(term._processed_actions.clone())
                if not len(loads):
                    initial.extend([grab(data.qpos,fixed),grab(data.qvel,fixed),grab(data.qacc_warmstart,fixed),grab(data.ctrl,fixed)])
                solve()
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                    meter.capture()
                loads.append(cpu(meter.normal).index_select(0,ids))
            with patch.object(term,'process_actions',recorded),patch.object(env.sim,'step',tick),patch.object(env,'_reset_idx',no_reset):
                for k in range(26):
                    env.step(torch.tensor(raw[k],device=env.device))
            assert len(loads)==130 and (env.common_step_counter,env._sim_step_counter)==(368,1840)
            meter.check()
            sent=torch.stack(targets).cpu().numpy()
            np.testing.assert_array_equal(sent,np.repeat(target,5,axis=0))
            f=out/(rep+'.npz')
            assert not f.exists()
            np.savez_compressed(f,q=initial[0],v=initial[1],warm=initial[2],ctrl=initial[3],
                loads=torch.stack(loads).cpu().numpy()[:,:,1:]/meter.weight,
                target_sha256=hashlib.sha256(sent.tobytes()).hexdigest(),worlds=fixed)
            progress(f'第{trial//4+1}组，已完成{trial+1}/16遍。位置{loc}，130个求解步，固定目标核对通过。')
        (out/'restores.json').write_text(json.dumps(stamp))
        progress('16遍固定目标重放已完成，等待逐组复算。')
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
