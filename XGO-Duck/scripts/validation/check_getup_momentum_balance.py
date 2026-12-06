"""Resolve trunk angular speed from whole-body momentum and relative joint velocities on one clock."""
import json
import numpy as np
import mujoco
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from check_getup_35_transfer import ROOT,checked
from verify_getup_rebound import save

OUT=ROOT/'records/reports/getup-momentum-balance'
PAIRS=((297,798),(677,344))


def main():
    OUT.mkdir(exist_ok=True)
    ledger=json.loads((ROOT/'project.json').read_bytes())['goal_execution']
    times=[];impulses=[];onsets=[];balance=[];windows=[];provenance=[]
    for experiment in ('getup_swing_step','getup_official_retry','getup_rebound','getup_tilt_knee'):
        n=ledger[experiment];path=checked(ROOT/n['collection'],n['collection_sha256'])
        folder=path.parent;raw=json.loads(path.read_bytes());plan=json.loads((folder/'protocol.json').read_bytes())
        if experiment=='getup_swing_step':
            model=Scene(configured(plan).scene,device='cpu').compile();data=mujoco.MjData(model)
            root=model.body('robot/trunk_base').id
            joints={model.joint(j).name.split('/')[-1]:model.jnt_dofadr[j] for j in range(1,model.njnt)}
        gaps=[]
        for role in ('original-first','original-repeat'):
            sub=folder/role;br=raw['branches'][role];part=br['chunks'][-1]
            with np.load(checked(sub/part['file'],part['sha256'])) as z:entered=z['roll_phase'][-1]==1
            with np.load(checked(sub/'native-load-torque.npz',br['native_sha256'])) as z:
                ids=z['worlds'];q=z['sample_qpos'].astype(float);v=z['sample_qvel'].astype(float);dt=z['dt']
            assert np.allclose(dt,.002)
            tq=q[:,:,3:7];angle=np.degrees(np.arccos(np.clip(1-2*(tq[:,:,1]**2+tq[:,:,2]**2),-1,1)))
            speed=(angle[:-10]-angle[10:])/.020
            provenance.append(dict(experiment=experiment,role=role,collection_sha256=n['collection_sha256'],native_sha256=br['native_sha256']))
            for fail,success in PAIRS:
                assert not entered[fail] and entered[success]
                gaps.append(speed[:,list(ids).index(success)]-speed[:,list(ids).index(fail)])
            if experiment!='getup_swing_step':continue
            with np.load(checked(sub/'solved-wrench.npz',br['wrench_sha256'])) as z:
                c=z['contacts'];com=z['com'];rw=z['worlds'];rotation=z['rot'];ctrl=z['control'];normal=z['normal_n']
            np.testing.assert_array_equal(ctrl,np.repeat(np.arange(100,113),10))
            F=c[...,4:7];m=np.cross(c[...,1:4]-com[:,:,None],F)+c[...,7:]
            mask=F[...,2]>0
            np.testing.assert_allclose((F[...,2]*mask).sum(-1),normal[...,0],atol=.0001)
            for b,w in enumerate(rw):
                col=list(ids).index(w);H=[];axes=[]
                for i in range(150):
                    data.qpos[:]=q[i,col];data.qvel[:]=v[i,col];mujoco.mj_forward(model,data);mujoco.mj_subtreeVel(model,data)
                    R=data.xmat[root].reshape(3,3);axis=np.cross(R[:,2],[0,0,1]);axis/=np.linalg.norm(axis)
                    mat=np.zeros((3,model.nv));mujoco.mj_angmomMat(model,data,mat,root)
                    h=mat@data.qvel;np.testing.assert_allclose(h,data.subtree_angmom[root],atol=1e-8)
                    inertia=mat[:,3:6]@R.T
                    np.testing.assert_allclose(inertia,inertia.T,atol=1e-8)
                    proj=np.linalg.solve(inertia.T,axis)*180/np.pi
                    terms=-(proj@mat)*data.qvel; external=proj@h
                    actual=np.degrees(axis@(R@data.qvel[3:6]))
                    np.testing.assert_allclose(actual,external+terms[6:].sum(),atol=1e-6)
                    row=dict(role=role,scene=w,ms=2*(i+1),tilt_deg=angle[i,col],trunk_deg_s=actual,
                        momentum_term=external,joint_term=terms[6:].sum())
                    row.update({name:terms[dof] for name,dof in joints.items()});times.append(row)
                    H.append(h.copy());axes.append(axis.copy())
                for lo in range(20,260,20):
                    hi=lo+20;sl=slice(lo//2,hi//2);axis=axes[(lo+10)//2-1]
                    row=dict(role=role,scene=w,start_ms=lo,end_ms=hi)
                    vec=np.zeros(3)
                    for group,label in enumerate(('other','head','left','right')):
                        use=(c[sl,b,:,0]==group)&mask[sl,b]
                        h=.002*(m[sl,b]*use[...,None]).sum(axis=(0,1));vec+=h
                        row[label+'_Nms']=axis@h
                    obs=H[hi//2-1]-H[lo//2-1]
                    row.update(solved_Nms=vec@axis,state_delta_Nms=obs@axis,abs_residual_Nms=abs((obs-vec)@axis))
                    impulses.append(row)
        common=np.min(gaps,axis=0)
        for th in (10,20,30):
            starts=np.flatnonzero(np.convolve((common>=th).astype(int),np.ones(15),'valid')==15)
            onsets.append(dict(experiment=experiment,threshold_deg_s=th,first_of_15_frames_ms=2*(starts[0]+11) if len(starts) else ''))
    for role in ('original-first','original-repeat'):
        for f,s in PAIRS:
            for lo,hi in [(80,100),(100,120),(140,160),(180,200),(200,220),(220,240)]:
                parts=[[r for r in times if r['role']==role and r['scene']==w and lo<r['ms']<=hi] for w in (f,s)]
                out=dict(role=role,focus=f,reference=s,start_ms=lo,end_ms=hi)
                for k in ('trunk_deg_s','momentum_term','joint_term',*joints):
                    out[k]=np.mean([v[k] for v in parts[1]])-np.mean([v[k] for v in parts[0]])
                balance.append(out)
    for n,rows in [('onsets',onsets),('native-momentum',times),('contact-impulse',impulses),('paired-terms',balance),('sources',provenance)]:
        save(OUT,n+'.csv',rows)
    print('verified',len(provenance),'originals;',len(times),'states')


if __name__=='__main__':main()
