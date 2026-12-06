"""Replay the parent at the intervention, check the next action history, and rescore the fixed cohort."""
import argparse
import json
import numpy as np
import onnxruntime as ort
from check_getup_35_transfer import ROOT,checked
from check_getup_rebound import FIXED,read_trace
from verify_getup_rebound import save



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--velocity-gate',action='store_true')
    family='getup_release_velocity' if parser.parse_args().velocity_gate else 'getup_momentum_balance'
    out=ROOT/'records/reports'/family.replace('_','-')
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][family]
    path=checked(ROOT/n['collection'],n['collection_sha256']);folder=path.parent
    raw=json.loads(path.read_bytes());cfg=json.loads((folder/'protocol.json').read_bytes())
    score=json.loads(checked(ROOT/n['result'],n['result_sha256']).read_bytes())
    decision=json.loads((out/'decision.json').read_bytes())['setting'];assert decision==cfg['left_hip']
    fork=json.loads(checked(folder/'fork.json',raw['fork_sha256']).read_bytes())
    journal=json.loads(checked(folder/'hip-knee-targets.json',raw['dose_sha256']).read_bytes())
    assert len(journal['rows'])==1 and journal['joints']==cfg['walking']['joint_names']
    k,ids,deltas=journal['rows'][0];assert k==103 and len(ids)==len(set(ids))
    target=np.array(decision['target_raw'],np.float32);home=np.array(cfg['environment']['model_home'])
    info=cfg['models'][cfg['common_getup_slot']]
    opts=ort.SessionOptions();opts.intra_op_num_threads=1
    ort_actor=ort.InferenceSession(str(checked(ROOT/info['model'],info['model_sha256'])),opts,providers=['CPUExecutionProvider'])
    roles=list(score['roles']);assert roles==['original-first','original-repeat','release-command']
    ends={};rows=[];curves=[];joint_rows=[];impulses=[]
    for role in roles:
        br=raw['branches'][role];sub=folder/role
        assert json.loads(checked(sub/'restored-fork.json',br['restore_sha256']).read_bytes())=={k:fork[k] for k in ('physical','controller_sha256')}
        t,ends[role]=read_trace(sub,br)
        assert ends[role].sum()==score['roles'][role]['entered']
        with np.load(sub/'release-poses.npz') as z:pose=z['poses']
        with np.load(checked(sub/'pre-roll-standing.npz',br['standing_sha256'])) as z:
            x=z['actor_input'][3:6];sent=z['raw'][3:5];actual=z['actual_target'][3];mode=z['mode'][3]
        if role==roles[-1]:
            selected=[]
            for w in np.flatnonzero((pose=='supine')&(mode==0)):
                parent=ort_actor.run(None,{ort_actor.get_inputs()[0].name:x[0,w][None]})[0][0]
                gap=np.linalg.norm(parent-target)
                velocity_ok=True
                if 'velocity_threshold' in decision:
                    velocity_ok=np.linalg.norm(x[0,w,20:34]-decision['velocity_center'])>decision['velocity_threshold']
                if gap>decision['threshold'] and velocity_ok:
                    selected.append(w);np.testing.assert_allclose(sent[0,w],target,atol=2e-6)
                    np.testing.assert_allclose(deltas[ids.index(w)],target-parent,atol=1e-5)
                else:np.testing.assert_allclose(sent[0,w],parent,atol=1e-5)
                np.testing.assert_allclose(actual[w],sent[0,w]+home,atol=2e-6)
                np.testing.assert_allclose(x[1,w,34:48],sent[0,w],atol=1e-7)
                nxt=ort_actor.run(None,{ort_actor.get_inputs()[0].name:x[1,w][None]})[0][0]
                np.testing.assert_allclose(sent[1,w],nxt,atol=1e-5)
                if w in FIXED:
                    for j,name in enumerate(journal['joints']):
                        joint_rows.append(dict(scene=w,joint=name,parent_raw=parent[j],sent_raw=sent[0,w,j],
                            applied_target_rad=actual[w,j],next_history=x[1,w,34+j]))
            assert sorted(ids)==selected
        with np.load(checked(sub/'native-load-torque.npz',br['native_sha256'])) as z:
            q=z['sample_qpos'];worlds=z['worlds'];assert np.allclose(z['dt'],.002)
        with np.load(checked(sub/'solved-wrench.npz',br['wrench_sha256'])) as z:
            contacts=z['contacts'];com=z['com'];world_ids=z['worlds']
        forces=contacts[...,4:7]
        moments=np.cross(contacts[...,1:4]-com[:,:,None],forces)+contacts[...,7:]
        for b,w in enumerate(world_ids):
            col=list(worlds).index(w)
            for lo in (60,80,100,180,200):
                sl=slice(lo//2,(lo+20)//2)
                qw,qx,qy,qz=q[(lo+10)//2-1,col,3:7].astype(float)
                up=np.array([2*(qx*qz+qw*qy),2*(qy*qz-qw*qx),1-2*(qx*qx+qy*qy)])
                axis=np.cross(up,[0.,0.,1.]);axis/=np.linalg.norm(axis)
                row=dict(role=role,scene=int(w),start_ms=lo,end_ms=lo+20)
                for group,label in enumerate(('other','head','left','right')):
                    mask=(contacts[sl,b,:,0]==group)&(forces[sl,b,:,2]>0)
                    row[label+'_Nms']=.002*axis@(moments[sl,b]*mask[...,None]).sum(axis=(0,1))
                impulses.append(row)
        for w in FIXED:
            j=list(worlds).index(w);tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,j,4]**2+q[:,j,5]**2),-1,1)))
            rows.append(dict(scene=w,role=role,trigger=int(role==roles[-1] and w in ids),pose=pose[w],
                speed_208_deg_s=(tilt[93]-tilt[103])/.02,tilt_300_deg=tilt[149],best_9s_deg=t[:450,w].min(),entered=int(ends[role][w])))
            for i,a in enumerate(t[:175,w]):
                curves.append(dict(role=role,scene=w,release_ms=20*(i+1),tilt_deg=round(a,3),changed=int(role==roles[-1] and w in ids and i==3)))
    recovered=sorted(set(FIXED)&set(np.flatnonzero(ends[roles[-1]]&~ends[roles[0]]&~ends[roles[1]])))
    lost=np.flatnonzero(~ends[roles[-1]]&ends[roles[0]]&ends[roles[1]])
    gained=np.flatnonzero(ends[roles[-1]]&~ends[roles[0]]&~ends[roles[1]])
    post=[];kept=True
    for basis in ('requested','actual'):
        for pose in ('prone','supine','left-side','right-side'):
            d=[score['roles'][r]['poses'][basis][pose] for r in roles]
            n0=[a['timely_holds'] for a in d];d0=[a['episodes'] for a in d]
            kept &= all(n0[-1]*d0[j]>=n0[j]*d0[-1] for j in (0,1))
            post.append(dict(basis=basis,pose=pose,**{r:f'{v}/{n}' for r,v,n in zip(roles,n0,d0)}))
    eligible=len(recovered)>=2 and kept and score['roles'][roles[-1]]['poses']['functional_coverage_gate']
    assert [list(map(int,recovered)),kept,eligible]==[score['recovered'],score['maintained'],score['eligible']]
    for file,values in [('trial-impulses',impulses),('postures',post),('fixed-eight',rows),('curves',curves),('command-example',joint_rows)]:save(out,file+'.csv',values)
    if 'velocity_threshold' in decision:
        exposed=np.zeros(len(ends[roles[0]]),bool)
        exposed[ids]=True
        strata=[]
        for label,mask in [('active',exposed),('inactive',~exposed)]:
            each={r:int(np.sum(mask&ends[r])) for r in roles}
            strata.append(dict(selection=label,size=int(mask.sum()),**each,
                gained=' '.join(map(str,gained[mask[gained]])),lost=' '.join(map(str,lost[mask[lost]]))))
        assert sum(row['size'] for row in strata)==len(exposed)
        save(out,'trigger-outcomes.csv',strata)
    receipt=dict(exposed=len(ids),fixed_exposed=sorted(set(ids)&set(FIXED)),entered=[int(ends[r].sum()) for r in roles],
        recovered=list(map(int,recovered)),gained=gained.tolist(),lost=lost.tolist(),triggered_lost=sorted(set(ids)&set(map(int,lost))),
        maintained=kept,eligible=eligible,learning_updates=raw['learning_updates'],collection_sha256=n['collection_sha256'],fork_sha256=raw['fork_sha256'])
    (out/'verification.json').write_text(json.dumps(receipt,indent=2));print(receipt)


if __name__=='__main__':main()
