"""Compare first angle crossings and integrate the recorded contact moment between them."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from analyze_getup_release_turn import ROOT,read,sha

LABELS=('other','head','left','right')


def save(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    p.add_argument('--neck-limit',action='store_true')
    args=p.parse_args();out=args.output
    n=read(ROOT/'project.json')['goal_execution']['getup_neck_limit' if args.neck_limit else 'getup_turn_window_probe']
    path=ROOT/n['collection'];assert sha(path)==n['collection_sha256']
    folder=path.parent;raw=read(path);cfg=read(folder/'protocol.json')
    assert raw['learning_updates']==0 and cfg['wrench_controls']==[115,132]
    fork=read(folder/'fork.json')
    assert raw['fork_sha256']==sha(folder/'fork.json')
    crossings=[];intervals=[];traces=[];pairs=[]
    names=cfg['walking']['joint_names']
    for role in raw['branches']:
        branch=raw['branches'][role];sub=folder/role
        assert read(sub/'restored-fork.json')=={k:fork[k] for k in ('physical','controller_sha256')}
        for file,key in [('solved-wrench.npz','wrench_sha256'),('native-load-torque.npz','native_sha256'),('pre-roll-standing.npz','standing_sha256')]:
            assert sha(sub/file)==branch[key]
        with np.load(sub/'solved-wrench.npz') as z:
            contact=z['contacts'];com=z['com'];rot=z['rot'];ids=z['worlds'];control=z['control'];normal=z['normal_n']
        with np.load(sub/'native-load-torque.npz') as z:
            mask=(z['control']>=115)&(z['control']<132)
            np.testing.assert_array_equal(z['control'][mask],control)
            assert np.allclose(z['dt'],.002)
            ix=[list(z['worlds']).index(w) for w in ids];q=z['sample_qpos'][:,ix]
            assert np.array_equal(np.flatnonzero(mask),np.arange(150,320))
        with np.load(sub/'pre-roll-standing.npz') as z:targets=z['actual_target']
        quat=q[:,:,3:7].astype(float)
        tilt=np.rad2deg(np.arccos(np.clip(1-2*(quat[:,:,1]**2+quat[:,:,2]**2),-1,1)))
        axis=np.cross(rot[...,2],[0.,0.,1.]);axis/=np.linalg.norm(axis,axis=-1,keepdims=True)
        f=contact[...,4:7];moment=np.cross(contact[...,1:4]-com[:,:,None],f)+contact[...,7:]
        m=(moment*axis[:,:,None]).sum(-1)
        tau={};load={}
        for group,name in enumerate(LABELS):
            use=(contact[...,0]==group)&(f[...,2]>0)
            tau[name]=(m*use).sum(-1);load[name]=(f[...,2]*use).sum(-1)
            if group:np.testing.assert_allclose(load[name],normal[:,:,group],atol=.0001)
        np.testing.assert_allclose(sum(load.values()),normal[:,:,0],atol=.0001)
        for j,w in enumerate(ids):
            indices={}
            for gate in range(85,34,-5):
                choices=np.flatnonzero(tilt[:,j]<=gate)
                assert len(choices)
                k=int(choices[0]);indices[gate]=k
                r=dict(role=role,scene=w,gate=gate,ms=(k+1)*2,speed_deg_s=(tilt[k-10,j]-tilt[k,j])/.02)
                for joint in ('neck_pitch','head_pitch','left_hip_pitch','right_hip_pitch','left_knee','right_knee'):
                    ix=names.index(joint);r[joint+'_target']=targets[k//10,w,ix];r[joint+'_actual']=q[k,j,raw['qpos_joint_addresses'][ix]]
                crossings.append(r)
            for gate in range(85,39,-5):
                start,end=indices[gate],indices[gate-5]
                assert 150<=start<end<320
                # The first sample is the solved state at the start angle; the next solve begins the interval.
                block=slice(start+1-150,end+1-150)
                r=dict(role=role,scene=w,from_deg=gate,to_deg=gate-5,start_ms=(start+1)*2,end_ms=(end+1)*2)
                for name in LABELS:
                    r[name+'_impulse_Nms']=.002*tau[name][block,j].sum()
                    r[name+'_mean_N']=load[name][block,j].mean()
                intervals.append(r)
            for i in range(len(control)):
                k=i+150
                traces.append(dict(role=role,scene=w,ms=(k+1)*2,tilt=tilt[k,j],speed=(tilt[k-10,j]-tilt[k,j])/.02,
                                   **{n+'_moment':tau[n][i,j] for n in LABELS},**{n+'_load':load[n][i,j] for n in LABELS}))
        for failed,success in ((297,798),(677,344)):
            for angle in range(85,34,-5):
                rows=[next(r for r in crossings if r['role']==role and r['scene']==w and r['gate']==angle) for w in (failed,success)]
                pairs.append(dict(role=role,failed=failed,success=success,gate=angle,
                    speed_gap=rows[1]['speed_deg_s']-rows[0]['speed_deg_s'],time_lag_ms=rows[0]['ms']-rows[1]['ms']))
    out.mkdir(exist_ok=True,parents=True)
    for name,rows in [('crossings',crossings),('intervals',intervals),('traces',traces),('pairs',pairs)]:
        save(out/(name+'.csv'),rows)
    onset={}
    for threshold in (10,20,30):
        good=[]
        for angle in range(85,34,-1):
            differences=[]
            for role in ('original-first','original-repeat'):
                for failed,success in ((297,798),(677,344)):
                    v=[next(r['speed'] for r in traces if r['role']==role and r['scene']==w and r['tilt']<=angle)
                       for w in (failed,success)]
                    differences.append(v[1]-v[0])
            good.append(min(differences)>=threshold)
        first=next((i for i in range(len(good)-2) if all(good[i:i+3])),None)
        onset[threshold]=85-first if first is not None else None
    (out/'verification.json').write_text(json.dumps(dict(collection_sha256=sha(path),fork_sha256=raw['fork_sha256'],
        first_three_degrees_at_threshold=onset,compared_roles=list(raw['branches']),window_ms=[300,640],physics_dt_s=.002,learning_updates=raw['learning_updates']),indent=2))

if __name__=='__main__':
    main()
