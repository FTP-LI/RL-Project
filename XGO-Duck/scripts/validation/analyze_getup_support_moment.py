"""Project each solved contact moment onto the instantaneous upright rotation axis."""
import json,sys
from pathlib import Path
import numpy as np
from analyze_getup_release_turn import ROOT,read,sha

OUT=ROOT/'records/reports/getup-support-moment'
def first(mask,n=3):
    hits=np.flatnonzero(np.convolve(mask.astype(int),np.ones(n),'valid')==n)
    return int(hits[0]) if hits.size else None
def analyze(mode):
    key='getup_support_moment'+('_probe' if mode=='probe' else '')
    node=read(ROOT/'project.json')['goal_execution'][key]
    source=ROOT/node['collection'];assert sha(source)==node['collection_sha256']
    raw=read(source);plan=read(source.parent/'protocol.json')
    out={};pairs=((297,798,140),(677,344,208));timeline={}
    for role,b in raw['branches'].items():
        sub=source.parent/role
        for filename,field in [('solved-wrench.npz','wrench_sha256'),('native-load-torque.npz','native_sha256'),('pre-roll-standing.npz','standing_sha256')]:
            assert sha(sub/filename)==b[field]
        with np.load(sub/'solved-wrench.npz') as z:
            f=z['contacts'][...,4:7];c=z['contacts'][...,1:4]-z['com'][:,:,None,:];free=z['contacts'][...,7:10];group=z['contacts'][...,0]
            active=np.arange(f.shape[2])[None,None,:]<z['count'][:,:,None]
            axis=np.cross(z['rot'][...,2],np.array([0.,0.,1.]));axis/=np.linalg.norm(axis,axis=-1,keepdims=True)
            ids=list(z['worlds']);moment=np.cross(c,f)+free
            torque={};force={};lever={};tangent={}
            for g in (0,1,2,3):
                mask=active & (group==g)
                F=(f*mask[...,None]).sum(2)
                if g:np.testing.assert_allclose(F[...,2],z['normal_n'][...,g],atol=1e-4)
                force[g]=F
                torque[g]=np.einsum('twj,twj->tw',(moment*mask[...,None]).sum(2),axis)
                cop=(c*(f[...,2]*mask)[...,None]).sum(2)/np.maximum(.000001,F[...,2,None])
                lever[g]=np.einsum('twj,twj->tw',cop,np.cross([0.,0.,1.],axis))*1000
                tangent[g]=torque[g]-lever[g]*F[...,2]/1000
            np.testing.assert_allclose(sum(F[...,2] for F in force.values()),z['normal_n'][...,0],atol=1e-4)
        with np.load(sub/'native-load-torque.npz') as z:
            ix=[list(z['worlds']).index(w) for w in ids]
            q=z['sample_qpos'][(z['control']>=100)&(z['control']<113)][:,ix].astype(float)
        tilt=np.degrees(np.arccos(np.clip(1-2*(q[...,4]**2+q[...,5]**2),-1,1)))
        vel=np.vstack([np.zeros(len(ids)),-np.diff(tilt,axis=0)/.002])
        with np.load(sub/'pre-roll-standing.npz') as z:cmd=z['actual_target'][:13]
        rows={};timeline[role]={}
        for w,s,limit in pairs:
            i,j=ids.index(w),ids.index(s);N=limit//2
            change=lambda x:(x[:,j]-x[:,i])[:N]
            M=change(torque[1]+torque[2]);S=change(vel)
            # Start at the outward swing: both trunks must be tipping outward.
            outward=(vel[:N,i]<0)&(vel[:N,j]<0)
            idxs={'moment':first(outward&(M>.005)), 'speed':first(outward&(S>10)), 'head':first(outward&(change(torque[1])>.005)), 'left':first(outward&(change(torque[2])>.005))}
            def sample(k):
                def pair(a):return a[k,[i,j]].round(6).tolist()
                return dict(ms=2*(k+1),speed=pair(vel),head_N=pair(force[1][...,2]),left_N=pair(force[2][...,2]),head_arm_mm=pair(lever[1]),left_arm_mm=pair(lever[2]),head_Nm=pair(torque[1]),left_Nm=pair(torque[2]),other_Nm=pair(torque[0]+torque[3]),head_tangential_Nm=pair(tangent[1]),left_tangential_Nm=pair(tangent[2]))
            timeline[role][w]=[sample(k) for k in range(N)]
            rows[w]=dict(events={x:sample(k) if k is not None else None for x,k in idxs.items()},end=sample(N-1),sensitivity={str(th):2*(k+1) if (k:=first(outward&(M>th))) is not None else None for th in (.0025,.005,.01)},commands={k:dict(zip(plan['walking']['joint_names'],(cmd[k,s]-cmd[k,w]).round(5).tolist())) for k in range(10)})
        out[role]=rows
    (OUT/(mode+'-mechanism.json')).write_text(json.dumps(out,indent=2)+'\n')
    (OUT/(mode+'-timeline.json')).write_text(json.dumps(timeline,separators=(',',':'))+'\n')
if __name__=='__main__':analyze(sys.argv[1])

