"""Align processed neck targets, solved neck joint velocity, and outward left contact moment."""
import json,sys
import numpy as np
from analyze_getup_release_turn import ROOT,read,sha

OUT=ROOT/'records/reports/getup-neck-order'
KEY='getup_neck_order'
def first(mask,count=3):
    ix=np.flatnonzero(np.convolve(mask.astype(int),np.ones(count),'valid')==count)
    return int(ix[0]) if ix.size else None
def analyze(source,tag):
    node=read(ROOT/'project.json')['goal_execution'][source]
    path=ROOT/node['collection'];assert sha(path)==node['collection_sha256']
    raw=read(path);folder=path.parent
    plan=read(folder/'protocol.json');joint=plan['walking']['joint_names'].index('neck_pitch')
    # Model has one free root, followed by hinge joints; address verified against CPU MJCF in the renderer.
    qa=raw['qpos_joint_addresses'][joint];va=qa-1
    rows={};events={}
    for role,b in raw['branches'].items():
        if tag!='formal' and not role.startswith('original-'):continue
        sub=folder/role
        for name,k in [('solved-wrench.npz','wrench_sha256'),('native-load-torque.npz','native_sha256'),('pre-roll-standing.npz','standing_sha256')]:assert sha(sub/name)==b[k]
        with np.load(sub/'solved-wrench.npz') as z:
            ids=list(z['worlds']);c=z['contacts'];f=c[...,4:7];mask=(c[...,0]==2)&(f[...,2]>0)
            m=(np.cross(c[...,1:4]-z['com'][:,:,None],f)+c[...,7:])*mask[...,None]
            axis=np.cross(z['rot'][...,2],[0.,0.,1.]);axis/=np.linalg.norm(axis,axis=-1,keepdims=True)
            tau=np.einsum('twi,twi->tw',m.sum(2),axis)
            np.testing.assert_allclose((f[...,2]*mask).sum(2),z['normal_n'][...,2],atol=1e-4)
        with np.load(sub/'native-load-torque.npz') as z:
            mask=(z['control']>=100)&(z['control']<113)
            np.testing.assert_array_equal(z['control'][mask],np.repeat(np.arange(100,113),10));assert np.allclose(z['dt'][mask],.002)
            ix=[list(z['worlds']).index(w) for w in ids]
            dq=z['sample_qvel'][mask][:,ix,va];q=z['sample_qpos'][mask][:,ix,qa]
            # Semi-implicit integration advances each hinge with its end-of-solve speed.
            np.testing.assert_allclose(np.diff(q,axis=0)/.002,dq[1:],atol=.001)
        with np.load(sub/'pre-roll-standing.npz') as z:target=z['actual_target'][:13,ids,joint]
        rows[role]={};events[role]={}
        for w,s,end in [(297,798,140),(677,344,208)]:
            i,j=ids.index(w),ids.index(s);pair=[i,j];n=end//2
            v=dq[:n,j]-dq[:n,i];cmd=target[:,j]-target[:,i]
            # Compare outward components only: a positive inward torque has zero outward component.
            outward=np.maximum(-tau[:n],0);relief=outward[:,i]-outward[:,j]
            ev={}
            for scale in (.5,1.,2.):
                times={}
                for name,x,threshold,time,span in [('command_lower',-cmd,.025,20,1),('command_higher',cmd,.025,20,1),('neck_slower_signed',-v,.10,2,3),('neck_faster_signed',v,.10,2,3),('left_outward_smaller',relief,.005,2,3)]:
                    k=first(x>=threshold*scale,span)
                    times[name]=None if k is None else (k+(time==2))*time
                ev[str(scale)]=times
            rows[role][w]=[dict(ms=2*k+2,command_ms=20*(k//10),target=target[k//10,pair].tolist(),speed=dq[k,pair].tolist(),angle=q[k,pair].tolist(),left_moment=tau[k,pair].tolist(),outward_reduction=float(relief[k])) for k in range(n)]
            events[role][w]=ev
    OUT.mkdir(exist_ok=True)
    for suffix,data in [('series',rows),('events',events)]:
        (OUT/f'{tag}-{suffix}.json').write_text(json.dumps(data,indent=1)+'\n',encoding='utf8')
if __name__=='__main__':
    for source,tag in ([('getup_support_moment_probe','probe'),('getup_support_moment','archive')] if sys.argv[1]=='archive' else [(KEY,'formal')]):analyze(source,tag)

