"""One left ankle increment at the same pre-action snapshot; never modify a limit. No policy update or hardware IO."""
from pathlib import Path
import fcntl,hashlib,json
from unittest.mock import patch
import numpy as np,torch,warp as wp
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork
from getup_support_credit_device import SolvedFloorLoad
root=Path(__file__).resolve().parents[2]
out=root/'records/evaluations/rise-ankle-increment'
exp=root/'records/experiments'/out.name
def read(p):return json.loads(p.read_bytes())
def check(p,h):
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,p
    return p
def progress(msg):
    print(msg,flush=True)
    (exp/'monitor.md').write_text('# 左踝单拍增量对照\n\n'+msg+'\n\n[查看已记录步骤](run.log) · [复查方案](protocol.md)\n')
def main():
    project=read(root/'project.json')
    task=project['staged_training_request']
    assert task['simulation_running'] and task['current_stage']==out.name and not task['learning_running'] and not task['deployment_authorized_now']
    node=project['goal_execution']['rise_ankle_increment']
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
    assert spec['steps']==29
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
            def act(k,branch):
                previous=term.previous_target.clone()
                action=ctl.action(k,env.obs_buf['actor'].clone(),previous)
                head=base.cpu(env.scene['head_ground_contact'].data.found[fixed]).reshape(len(fixed),-1).any(-1)
                result=pivot(env,k,action,previous,meter)
                assert result is not None
                ids,sent=result
                before=sent.clone()
                if k==353 and branch=='C':
                    for j,w in enumerate(ids):
                        if w not in pivot.rises or pivot.rises[w].replay.entry!=347:continue
                        prev=previous[w,4]-pivot.home[4]
                        if sent[j,4]>prev:sent[j,4]=torch.maximum(prev,sent[j,4]-spec['increment'])
                action.raw[ids]=sent;ctl.commands.history[0,ids]=sent
                change=base.cpu((sent-before))
                if k==353:print('INTERVENTION',loc,branch,[int(w) for i,w in enumerate(ids) if abs(change[i,4])>2.e-5],flush=True)
                assert np.all(np.delete(change,4,1)==0)
                load=grab(meter.normal,fixed)[:,1:]/meter.weight
                entry=np.array([pivot.rises[w].replay.entry if w in pivot.rises and pivot.rises[w].replay.entry is not None else -1 for w in fixed])
                q=grab(data.qpos,fixed);v=grab(data.qvel,fixed)
                _,_,done,timeout,_=env.step(action.raw)
                assert not timeout.any() and not done[fixed].any() and env._sim_step_counter==5*(k+1)
                issued=base.cpu(term._processed_actions[fixed])
                if k==342:np.testing.assert_allclose(base.cpu(term._processed_actions),target[0],atol=2e-5,rtol=0)
                return dict(q=q,v=v,prev=base.cpu(previous[fixed]),u=issued,load=load,head=head,entry=entry)
            with patch.object(env,'_reset_idx',no_reset):
                for k in range(342,353):act(k,'prefix')
            assert (env.common_step_counter,env._sim_step_counter)==(353,1765)
            frozen=base.make_fork(env,ctl,actors,plan)
            tracker=snap.extra(pivot)
            lift={w:int(r.first_lift) for w,r in pivot.rises.items() if hasattr(r,'first_lift')}
            here=snap.digest(snap.signature(dict(tracker=tracker,lift=lift)))
            folder2=Path.home()/'XGO-Duck'/out.name/loc
            folder2.mkdir(parents=True,exist_ok=True)
            assert not (folder2/'physical.pt.gz').exists()
            archive_hash=snap.save_fork(frozen,folder2/'physical.pt.gz')
            torch.save(dict(tracker=tracker,lift=lift),folder2/'paths.pt')
            memhash=hashlib.sha256((folder2/'paths.pt').read_bytes()).hexdigest()
            receipts=[]
            for branch in spec['roles']:
                start=frozen.restore()
                assert start['physical']['counters']==[353,1765]
                snap.put(pivot,tracker)
                for w,value in lift.items():pivot.rises[w].first_lift=value
                for r in pivot.rises.values():r.__class__=NeckRelease
                assert snap.digest(snap.signature(dict(tracker=snap.extra(pivot),lift=lift)))==here
                receipts.append(dict(proof=start,controller=here,physical_sha256=archive_hash,paths_sha256=memhash))
                samples=[];micro=[]
                def capture():
                    pose=grab(data.qpos,fixed);velocity=grab(data.qvel,fixed)
                    result=solve()
                    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                        meter.capture()
                    micro.append(dict(pose=pose,velocity=velocity,force=grab(meter.normal,fixed)[:,1:]/meter.weight,
                       torque=grab(data.qfrc_actuator,fixed)[:,6:],after=grab(data.qpos,fixed),after_v=grab(data.qvel,fixed)))
                    return result
                with patch.object(env,'_reset_idx',no_reset),patch.object(env.sim,'step',capture):
                    for k in range(353,371):samples.append(act(k,branch))
                meter.check()
                assert len(micro)==90 and receipts[-1]==receipts[0]
                row={key:np.stack([s[key] for s in group]) for group in (samples,micro) for key in group[0]}
                np.savez_compressed(out/(loc+'-'+branch+'.npz'),worlds=fixed,**row)
                progress(f'{loc}位置，{branch}组已完成18拍，核对90个求解步。')
            (out/(loc+'-fork.json')).write_text(json.dumps(receipts))
            del frozen
        progress('两个位置的三组对照已完成，等待逐拍复算。')
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
