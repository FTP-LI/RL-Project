"""Align ground wrenches with trunk response at solver cadence. No policy update or hardware IO."""
from pathlib import Path
import fcntl,hashlib,json
from unittest.mock import patch
import numpy as np,torch,warp as wp
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork
from getup_support_credit_device import SolvedFloorLoad
root=Path(__file__).resolve().parents[2]
out=root/'records/evaluations/rise-ground-torque'
exp=root/'records/experiments'/out.name
def read(p):return json.loads(p.read_bytes())
def check(p,h):
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,p
    return p
def progress(msg):
    print(msg,flush=True)
    (exp/'monitor.md').write_text('# 足底切向力与转速\n\n'+msg+'\n\n[查看已记录步骤](run.log) · [复查方案](protocol.md)\n')
def main():
    project=read(root/'project.json')
    task=project['staged_training_request']
    assert task['simulation_running'] and task['current_stage']==out.name and not task['learning_running'] and not task['deployment_authorized_now']
    node=project['goal_execution']['rise_ground_torque']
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
    assert spec['steps']==88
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
        import capture_online_handoff_snapshot as snap
        from test_standing_transfer_repeatability import NeckRelease
        memory=check(path.parent/'paths.pt',proof['paths_sha256'])
        payload=torch.load(memory,weights_only=False,map_location=env.device)
        assert snap.digest(snap.signature(payload))==proof['memory']
        slot=plan['getup_weight_comparison']['model_by_role'][role]
        assert slot=='guidance-supine-choice'
        # Match the original role-specific supine selection after the latch is restored.
        def choose_supine(obs):return actors[slot](obs)
        actors['getup'].parent.candidate.forward=choose_supine
        order=spec['order']
        names=plan['walking']['joint_names']
        assert ledger['qpos_joint_addresses']==list(range(7,21))
        # Confirm the entire batch was active at the final pre-fork state.
        for part in ledger['branches'][role]['chunks']:
            if part['first']<=342<=part['first']+99:
                with np.load(check(folder/role/part['file'],part['sha256'])) as z:
                    assert z['active'][342-part['first'],fixed].all()
        import mujoco_warp as mjwarp
        watch=spec['watch']
        trunk=env.sim.mj_model.body('robot/trunk_base').id
        assert hasattr(data,'subtree_com') and hasattr(data,'qfrc_constraint')
        assert spec['first_capture']==380 and spec['end_capture']==424 and watch==[223,297,439,677]
        sensor=SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.2)
        def capture():
            step=env._sim_step_counter-1
            if not 1900<=step<2120:return solve()
            assert step==1900+len(micro)
            q=grab(data.qpos,watch);v=grab(data.qvel,watch)
            result=solve()
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                sensor.capture()
                n=int(data.nacon.numpy()[0])
                assert 0<=n<sensor.capacity
                pair=cpu(data.contact.geom)[:n]
                world=cpu(data.contact.worldid)[:n]
                active=(world==watch[0])
                for w in watch[1:]:active|=world==w
                ids=torch.nonzero(active&((pair[:,0]==0)^(pair[:,1]==0)),as_tuple=False)[:,0].contiguous()
                size=len(ids)
                if size:
                    selected=ids.to(torch.int32).contiguous()
                    force=wp.zeros(size,dtype=wp.spatial_vector,device=env.sim.wp_device)
                    mjwarp.contact_force(env.sim.wp_model,data,wp.from_torch(selected),True,force)
                    # World force is defined on geom 2. Keep both IDs for the independent signed sum.
                    pts=np.column_stack((base.cpu(world[ids]),base.cpu(pair[ids]),grab(data.contact.pos,ids),force.numpy()))
                else:pts=np.empty((0,12))
                points.append(pts)
                micro.append(dict(q=q,v=v,after=grab(data.qpos,watch),after_v=grab(data.qvel,watch),
                    normal=grab(sensor.normal,watch),constraint=grab(data.qfrc_constraint,watch)[:,:6],
                    com=base.cpu(cpu(data.subtree_com)[watch,trunk]).copy(),
                    actuator=grab(data.qfrc_actuator,watch)[:,6:]))
            return result
        for trial,loc in enumerate(order):
            if trial:assert fork.restore()==got
            assert (env.common_step_counter,env._sim_step_counter)==(342,1710)
            rep=f'{trial:02d}-{loc}'
            pivot=snap.current.Record(env,plan,out,observer=None)
            snap.put(pivot,{key:value for key,value in payload.items() if key!='lift'})
            for w,value in payload['lift'].items():pivot.rises[w].first_lift=value
            for r in pivot.rises.values():r.__class__=NeckRelease
            restored=snap.extra(pivot)
            restored['lift']={w:int(r.first_lift) for w,r in pivot.rises.items() if hasattr(r,'first_lift')}
            assert snap.digest(snap.signature(restored))==proof['memory']
            np.testing.assert_array_equal(grab(data.qpos,focus),archive['pre_qpos'][0,0])
            np.testing.assert_array_equal(grab(data.qvel,focus),archive['pre_qvel'][0,0])
            shifted=shift(grab(data.qpos,fixed),fixed,'xy' if loc=='xy' else '')
            cpu(data.qpos)[fixed]=torch.as_tensor(shifted,device=env.device)
            torch.cuda.synchronize()
            np.testing.assert_array_equal(grab(data.qpos,fixed),shifted)
            live=np.ones(len(fixed),bool);samples=[]
            micro=[];points=[]
            with patch.object(env,'_reset_idx',no_reset),patch.object(env.sim,'step',capture):
                for k in range(342,430):
                    previous=term.previous_target.clone()
                    sensed=env.obs_buf['actor'].clone()
                    action=ctl.action(k,sensed,previous)
                    inp=base.cpu(action.actor_input[fixed])
                    head=base.cpu(env.scene['head_ground_contact'].data.found[fixed]).reshape(len(fixed),-1).any(-1)
                    result=pivot(env,k,action,previous,meter)
                    if result is not None:
                        ids,sent=result
                        action.raw[ids]=sent
                        ctl.commands.history[0,ids]=sent
                    loads=grab(meter.normal,fixed)[:,1:]/meter.weight
                    frozen=base.cpu(previous[fixed])
                    entry=np.array([pivot.rises[w].replay.entry if w in pivot.rises and pivot.rises[w].replay.entry is not None else -1 for w in fixed])
                    _,_,done,timeout,_=env.step(action.raw)
                    live &= ~base.cpu(done[fixed]).reshape(-1).astype(bool)
                    assert not timeout.any() and (env.common_step_counter,env._sim_step_counter)==(k+1,5*(k+1))
                    issued=base.cpu(term._processed_actions[fixed])
                    if k==342:
                        observed=base.cpu(term._processed_actions)
                        diff=abs(observed-target[0])
                        print('FIRST_TARGET',rep,slot,abs(base.cpu(action.raw)-raw[0]).max(),diff.max(),np.where(diff.max(1)>2e-5)[0][:15],flush=True)
                        np.testing.assert_allclose(observed,target[0],atol=2e-5,rtol=0)
                        np.savez_compressed(out/(rep+'-first.npz'),motor=observed,reference=target[0])
                    feet=base.cpu(env.scene['feet_ground_contact'].data.found[fixed]).reshape(len(fixed),2,-1).any(-1)
                    samples.append(dict(issued=issued,prev=frozen,sensed=inp,load=loads,head=head,entry=entry,
                      q=grab(data.qpos,fixed),v=grab(data.qvel,fixed),feet=feet,active=live.copy()))
                    if k in (342,359,379,399,419,429):
                        progress(f'第{trial+1}/4遍，位置{loc}，已记录第{k+1}步。')
            meter.check()
            sensor.check()
            assert len(micro)==220
            np.savez_compressed(out/(rep+'-ground.npz'),worlds=watch,kind=kind,weight=sensor.weight,
                edges=np.r_[0,np.cumsum([len(pts) for pts in points])],pts=np.concatenate(points),
                **{n:np.stack([r[n] for r in micro]) for n in micro[0]})
            file=out/(rep+'.npz');assert not file.exists()
            np.savez_compressed(file,worlds=fixed,initial=shifted,**{n:np.stack([r[n] for r in samples]) for n in samples[0]})
            (out/(rep+'.json')).write_text(json.dumps(dict(restored=got,planner=proof['memory'],paths=sorted(map(int,pivot.rises)))))
        progress('四遍采集完成，等待核对力矩和转动时刻。')
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
