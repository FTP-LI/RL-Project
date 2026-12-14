"""Two fixed-command replays and isolated native pose queries. No policy update or hardware IO."""
from pathlib import Path
import fcntl,hashlib,json
from unittest.mock import patch
import numpy as np,torch,warp as wp
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork
from getup_support_credit_device import SolvedFloorLoad
root=Path(__file__).resolve().parents[2]
out=root/'records/evaluations/rise-plane-shift'
exp=root/'records/experiments'/out.name
def read(p):return json.loads(p.read_bytes())
def check(p,h):
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,p
    return p
def progress(msg):
    print(msg,flush=True)
    (exp/'monitor.md').write_text('# 水平位置复查\n\n'+msg+'\n\n[查看已记录步骤](run.log) · [复查方案](protocol.md)\n')
def main():
    project=read(root/'project.json')
    task=project['staged_training_request']
    assert task['simulation_running'] and task['current_stage']==out.name and not task['learning_running'] and not task['deployment_authorized_now']
    node=project['goal_execution']['rise_plane_shift']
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
        def observe(label,t,worlds):
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                meter.capture()
            meter.check()
            force=grab(data.efc.force,worlds)
            loads=grab(meter.normal,worlds)[:,1:]/meter.weight
            computed=np.zeros_like(loads,dtype=float)
            nefc=grab(data.nefc,worlds)
            n=int(data.nacon.numpy()[0]);c=data.contact
            worldid=c.worldid.numpy()[:n];slots=np.flatnonzero(np.isin(worldid,worlds))
            used=worldid[slots];idx=torch.as_tensor(slots,device=env.device)
            pairs=grab(c.geom,idx);loc=grab(c.pos,idx);dist=grab(c.dist,idx)
            dim=grab(c.dim,idx);addr=grab(c.efc_address,idx)
            for ii,w in enumerate(used):
                a,b=map(int,pairs[ii])
                if meter.floor not in (a,b):continue
                geom=b if a==meter.floor else a
                ch=int(kind[geom])
                if ch<1:continue
                j=worlds.index(int(w))
                address=int(addr[ii,0]);width=int(dim[ii])
                count=2*(width-1) if cone==0 and width>1 else 1
                parts=[] if address<0 else force[j,address:address+count].astype(float).tolist()
                if address>=0:assert address+count<=int(nefc[j]) and len(parts)==count
                normal=max(0.,sum(parts))
                computed[j,ch-1]+=normal/meter.weight
                hits.append([label,t,int(w),ch,geom,int(slots[ii]),*map(float,loc[ii]),float(dist[ii]),address,width,parts])
            np.testing.assert_allclose(computed,loads,rtol=2e-6,atol=1e-6)
            for j,w in enumerate(worlds):
                frames.append([label,t,w,int(nefc[j]),*map(float,loads[j])])
        def no_reset(*args,**kw):raise AssertionError('Unexpected reset')
        def save(tag):
            payload=dict(frames=frames,hits=hits,weight=meter.weight,cone=cone,proof=got,dt=spec['dt'])
            f=out/(tag+'.json')
            assert not f.exists()
            f.write_text(json.dumps(payload,allow_nan=False)+'\n')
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
        for rep in ['first','repeat']:
            if rep=='repeat':assert fork.restore()==got
            assert (env.common_step_counter,env._sim_step_counter)==(342,1710)
            hits=[];frames=[];poses=[];rates=[];cmd=[];af=[];cf=[]
            np.testing.assert_array_equal(grab(data.qpos,focus),archive['pre_qpos'][0,0])
            np.testing.assert_array_equal(grab(data.qvel,focus),archive['pre_qvel'][0,0])
            shifted=shift(grab(data.qpos,fixed),fixed,'xy')
            cpu(data.qpos)[fixed]=torch.as_tensor(shifted,device=env.device)
            torch.cuda.synchronize()
            np.testing.assert_array_equal(grab(data.qpos,fixed),shifted)
            def recorded(action):
                process(action)
                dest=torch.as_tensor(target[k],device=env.device)
                term._processed_actions.copy_(dest);term.previous_target.copy_(dest)
            def tick():
                t=len(poses);assert t//5==k
                np.testing.assert_array_equal(base.cpu(term._processed_actions),target[k])
                poses.append(grab(data.qpos,fixed));rates.append(grab(data.qvel,fixed))
                cmd.append(base.cpu(term._processed_actions)[fixed].copy())
                solve()
                observe(rep,t,fixed)
                af.append(grab(data.qfrc_actuator,fixed));cf.append(grab(data.qfrc_constraint,fixed))
            with patch.object(term,'process_actions',recorded),patch.object(env.sim,'step',tick),patch.object(env,'_reset_idx',no_reset):
                for k in range(26):
                    env.step(torch.tensor(raw[k],device=env.device))
                    if k%5==0:progress(('双轴平移甲' if rep=='first' else '双轴平移乙')+f'已重放{k+1}/26拍，记录{len(poses)}个求解步。')
            assert len(poses)==130 and (env.common_step_counter,env._sim_step_counter)==(368,1840)
            np.savez_compressed(out/(rep+'.npz'),worlds=fixed,q=poses,v=rates,u=cmd,act=af,constraint=cf)
            save(rep)
        # Separate restored simulator, isolated forward queries only. No integration.
        for variant in spec['variants']:
            for rep in ['query1','query2']:
                assert fork.restore()==got
                hits=[];frames=[]
                for arm in range(3):
                    for t in spec['frames']:
                        for field,source in [('qpos','pre_qpos'),('qvel','pre_qvel'),('ctrl','pre_ctrl'),('qacc_warmstart','pre_qacc_warmstart')]:
                            values=archive[source][arm,t]
                            if field=='qpos':values=shift(values,focus,variant)
                            cpu(getattr(data,field))[focus]=torch.as_tensor(values,device=env.device)
                        torch.cuda.synchronize()
                        env.sim.forward()
                        np.testing.assert_array_equal(grab(data.qpos,focus),shift(archive['pre_qpos'][arm,t],focus,variant))
                        np.testing.assert_array_equal(grab(data.qvel,focus),archive['pre_qvel'][arm,t])
                        observe(rep+'-'+str(arm),t,focus)
                    progress(variant+rep+'已核对'+str(arm+1)+'/3组历史姿态。')
                assert env._sim_step_counter==1710
                save(variant+"-"+rep)
        progress('两遍固定目标重放与四种位置各两遍历史姿态复查已记录，等待独立复算。')
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
