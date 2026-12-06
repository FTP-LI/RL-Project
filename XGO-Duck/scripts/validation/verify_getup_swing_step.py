"""Recheck the actual three-joint target and first right-foot load at 2ms resolution."""
import json
import mujoco
import numpy as np
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from check_getup_35_transfer import ROOT,checked
from check_getup_rebound import FIXED,read_trace
from verify_getup_rebound import save


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_swing_step']
    path=checked(ROOT/node['collection'],node['collection_sha256']);folder=path.parent
    out=(ROOT/node['result']).parent
    score=json.loads(checked(ROOT/node['result'],node['result_sha256']).read_bytes());raw=json.loads(path.read_bytes())
    plan=json.loads((folder/'protocol.json').read_bytes());cfg=plan['left_hip']
    assert cfg==json.loads((out/'decision.json').read_bytes())['setting']
    model=Scene(configured(plan).scene,device='cpu').compile();data=mujoco.MjData(model)
    foot=model.geom('robot/right_foot_collision').id;root=model.body('robot/trunk_base').id
    fork=json.loads(checked(folder/'fork.json',raw['fork_sha256']).read_bytes())
    roles=list(score['roles']);assert roles==['original-first','original-repeat','swing-step']
    joints=cfg['swing_joints'];cols=[plan['walking']['joint_names'].index(j) for j in joints]
    ad=[model.joint('robot/'+j).qposadr.item() for j in joints]
    home=np.array(plan['environment']['model_home'])
    journal=json.loads(checked(folder/'hip-knee-targets.json',raw['dose_sha256']).read_bytes())
    assert journal['joints']==joints
    deltas={}
    for k,ids,changes in journal['rows']:
        assert len(ids)==len(set(ids));assert np.max(np.abs(changes))<=cfg['joint_cap_rad']+1e-5
        for w,change in zip(ids,changes):deltas[k,w]=np.array(change)
    exposed=sorted({w for k,w in deltas});contacts=[];curves=[];summary=[];ends={};maxerr=0
    for r in roles:
        sub=folder/r;br=raw['branches'][r]
        assert json.loads(checked(sub/'restored-fork.json',br['restore_sha256']).read_bytes())=={k:fork[k] for k in ('physical','controller_sha256')}
        t,ends[r]=read_trace(sub,br);assert ends[r].sum()==score['roles'][r]['entered']
        with np.load(sub/'release-poses.npz') as z:poses=z['poses']
        with np.load(checked(sub/'native-load-torque.npz',br['native_sha256'])) as z:
            assert np.allclose(z['dt'],.002)
            q=z['sample_qpos'];ids=z['worlds'];loads=z['load_bw'][:,:,3]
            np.testing.assert_array_equal(z['control'],np.repeat(np.arange(100,160),10))
        if r==roles[-1]:
            with np.load(checked(sub/'pre-roll-standing.npz',br['standing_sha256'])) as z:
                targets=z['actual_target'];actions=z['raw'];mode=z['mode']
            for (k,w),change in deltas.items():
                assert poses[w]=='supine' and mode[k-100,w]==0
                difference=targets[k-100,w]-(actions[k-100,w]+home)
                expected=np.zeros(14);expected[cols]=change
                err=np.max(abs(difference-expected));maxerr=max(err,maxerr);assert err<2e-5
        for w in FIXED:
            col=np.flatnonzero(ids==w).item()
            entry=np.flatnonzero(t[:,w]<=35)[0];start=101+entry
            choices=[k for k in range(start,min(start+16,160)) if loads[(k-100)*10-1,col]<=cfg['unloaded_bw']]
            changed=sorted(k for k,j in deltas if j==w) if r==roles[-1] else []
            summary.append(dict(scene=w,role=r,pose=poses[w],first35_ms=20*(entry+1),modified_steps=len(changed),
                min_tilt_9s=t[:450,w].min(),entered=int(ends[r][w])))
            for i,a in enumerate(t[:175,w]):
                curves.append(dict(scene=w,role=r,release_ms=(i+1)*20,tilt_deg=round(a,3),changed=int(100+i in changed)))
            if not choices:assert not changed;continue
            k=choices[0];i=(k-100)*10-1
            if changed:
                assert changed[0]>=k and changed[-1]<k+cfg['max_controls']
                assert all(loads[(u-100)*10-1,col]<=cfg['unloaded_bw'] for u in range(k,changed[-1]+1))
            data.qpos[:]=q[i,col];mujoco.mj_forward(model,data)
            axis=data.xmat[root].reshape(3,3)[:2,0].copy();axis/=np.linalg.norm(axis)
            origin=data.geom_xpos[foot].copy();com0=data.subtree_com[root].copy()
            result=dict(scene=w,role=r,start_ms=2*(i+1),modified_steps=len(changed))
            after=loads[i+1:,col]
            for label,threshold,hold in [('first',.001,1),('sustained',.10,3)]:
                good=(after>threshold).astype(int)
                steps=np.flatnonzero(np.convolve(good,np.ones(hold,dtype=int),'valid')==hold) if len(good)>=hold else []
                result[label+'_ms']='';result[label+'_foot_mm']='';result[label+'_com_mm']='';result[label+'_foot_ahead_com_mm']=''
                if len(steps):
                    end=i+1+steps[0];data.qpos[:]=q[end,col];mujoco.mj_forward(model,data)
                    result[label+'_ms']=2*(end-i)
                    result[label+'_foot_mm']=1000*(data.geom_xpos[foot]-origin)[:2]@axis
                    result[label+'_com_mm']=1000*(data.subtree_com[root]-com0)[:2]@axis
                    result[label+'_foot_ahead_com_mm']=1000*(data.geom_xpos[foot]-data.subtree_com[root])[:2]@axis
            contacts.append(result)
    save(out,'landing.csv',contacts);save(out,'curves.csv',curves);save(out,'fixed-eight.csv',summary)
    gain=np.flatnonzero(ends[roles[2]]&~ends[roles[0]]&~ends[roles[1]])
    loss=np.flatnonzero(~ends[roles[2]]&ends[roles[0]]&ends[roles[1]])
    recovered=sorted(set(map(int,gain))&set(FIXED));kept=True;counts=[]
    for basis in ('requested','actual'):
        for pose in ('prone','supine','left-side','right-side'):
            items=[score['roles'][r]['poses'][basis][pose] for r in roles]
            n=[v['timely_holds'] for v in items];d=[v['episodes'] for v in items]
            kept &= all(n[2]*d[i]>=n[i]*d[2] for i in (0,1))
            counts.append(dict(basis=basis,pose=pose,**{r:f'{a}/{b}' for r,a,b in zip(roles,n,d)}))
    save(out,'postures.csv',counts)
    eligible=len(recovered)>=2 and kept and score['roles'][roles[2]]['poses']['functional_coverage_gate']
    assert [recovered,kept,eligible]==[score['recovered'],score['maintained'],score['eligible']]
    receipt=dict(collection_sha256=node['collection_sha256'],fork_sha256=raw['fork_sha256'],entered=[int(ends[r].sum()) for r in roles],
        exposed=len(exposed),fixed_exposed=sorted(set(FIXED)&set(exposed)),modified_world_steps=len(deltas),target_error=maxerr,
        gained=gain.tolist(),lost=loss.tolist(),recovered=recovered,maintained=kept,eligible=eligible,learning_updates=raw['learning_updates'])
    (out/'verification.json').write_text(json.dumps(receipt,indent=2));print(receipt)


if __name__=='__main__':main()
