"""Two independent clocks for the same measured 677 trajectories, without advancing physics."""
import json,hashlib,csv,io,sys
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-turn-history'
batch=out.parent/'rise-knee-batch'
local=out.parent/'rise-knee-phase'
raw=base/'records/evaluations/rise-knee-batch'
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):
    with f.open() as h:return list(csv.DictReader(h))
def table(f,records):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(records[0]),lineterminator='\n')
    w.writeheader()
    for rec in records:
        w.writerow({key:round(float(v),7) if isinstance(v,(float,np.floating)) else v for key,v in rec.items()})
    if '--export' in sys.argv:f.write_bytes(buf.getvalue().encode())
    assert f.read_bytes()==buf.getvalue().encode(),f
def mv(A,B):return np.einsum('nij,nj->ni',A,B)
def rotation(q):
    w,x,y,z=(q/np.linalg.norm(q,axis=1)[:,None]).T
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                     2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],1).reshape(-1,3,3)
roles=['alternate-a','alternate-b','phase-a','phase-b']
entry=[354,354,354,355]
assert [int(next(v['entry'] for v in rows(batch/'step401.csv') if v['role']==r and v['world']=='677')) for r in roles]==entry
meta=read(local/'receipt.json')
snap=meta['snapshots']['677']
assert sha(local/'677.npz')==meta['traces']['677']
joints=read(out.parent/'rise-contact-pair/receipt.json')['names']
f=out/'rigid.npz'
if '--native' in sys.argv:
    import mujoco as mj
    from review_standing_transfer_repeatability import window,motor,verified
    node=read(base/'project.json')['goal_execution']['rise_knee_batch']
    archive=read(verified(base/node['collection'],node['collection_sha256']))
    model=raw/'phase-a/pivot-journal/native-planner.mjb'
    model_hash=sha(model)
    assert model_hash==read(base/'configs/experiments/rise_knee_phase.json')['model_hash']
    m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m)
    trunk=m.body('robot/trunk_base').id
    assert [m.joint(i).name.split('/')[-1] for i in range(1,m.njnt)]==joints
    q=np.empty((4,49,21));v=np.empty((4,49,20));u=np.empty((4,49,14))
    com=np.empty((4,49,3));H=com.copy();M=np.empty((4,49,3,20))
    ankle=np.empty((4,49,2,3));foot_z=np.empty((4,49,2))
    for i,r in enumerate(roles):
        if i<2:
            with np.load(local/'677.npz') as z:
                idx=snap['order'].index(r);sl=slice(354-snap['clock'],403-snap['clock'])
                q[i],v[i],u[i]=[z[key][idx,sl] for key in ('q','v','received')]
        else:
            desc=archive['branches'][r]
            a=window(raw/r,desc,354,402)
            sent,_=motor(raw/r,desc)
            q[i],v[i],u[i]=a['qpos'][:,677],a['qvel'][:,677],sent[254:303,677]
        for j in range(49):
            d.qpos[:]=q[i,j];d.qvel[:]=v[i,j]
            mj.mj_normalizeQuat(m,d.qpos);mj.mj_forward(m,d);mj.mj_subtreeVel(m,d)
            mj.mj_angmomMat(m,d,M[i,j],trunk)
            com[i,j],H[i,j]=d.subtree_com[trunk],d.subtree_angmom[trunk]
            for h,k in enumerate((5,14)):
                body=m.jnt_bodyid[k]
                ankle[i,j,h]=d.xanchor[k]
                jac=np.empty((3,20))
                mj.mj_jacBody(m,d,None,jac,body)
                foot_z[i,j,h]=jac[2]@v[i,j]
    np.savez_compressed(f,q=q,v=v,u=u,M=M,H=H,com=com,ankle=ankle,foot_z=foot_z,model_hash=model_hash)
with np.load(f) as z:
    q,v,u,M,H,com,ankle,foot_z=[z[k] for k in ['q','v','u','M','H','com','ankle','foot_z']]
    assert str(z['model_hash'])==read(base/'configs/experiments/rise_knee_phase.json')['model_hash']
with np.load(batch/'poses.npz') as z:
    np.testing.assert_array_equal(q[2:],z['q'][2:,178:227,1])
with np.load(local/'677.npz') as z:
    for i in [0,1]:
        for value,key in [(q,'q'),(u,'received'),(v,'v')]:
            np.testing.assert_array_equal(value[i],z[key][snap['order'].index(roles[i]),7:56])
parts=[];samples=[];features={}
for i,r in enumerate(roles):
    R=rotation(q[i,:,3:7])
    inertia=M[i,:,:,3:6]@R.transpose(0,2,1)
    np.testing.assert_allclose(mv(M[i],v[i]),H[i],atol=1e-9,rtol=0)
    np.testing.assert_allclose(inertia,inertia.transpose(0,2,1),atol=1e-9)
    assert np.linalg.eigvalsh(inertia).min()>0
    G=np.linalg.inv(inertia)
    body=mv(R,v[i,:,3:6])[:,2]
    external=mv(G,H[i])[:,2]
    joint=-(G@M[i,:,:,6:])[:,2]*v[i,:,6:]
    np.testing.assert_allclose(body,external+joint.sum(1),atol=1e-8,rtol=0)
    # Resolve the absolute foot spin into inherited trunk spin and relative joint terms.
    geom=out.parent/'rise-contact-phase/geometry.npz'
    assert sha(geom)==read(base/'configs/experiments/rise_contact_pair.json')['sources'][geom.relative_to(base).as_posix()]
    with np.load(geom) as z:axes=z['axes']
    A=R.copy()
    terms={}
    for j in range(9,14):
        a=axes[j];x,y,z=a
        skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        terms[joints[j]]=(A@a)[:,2]*v[i,:,6+j]
        phi=q[i,:,7+j,None,None]
        A=A@(np.eye(3)+np.sin(phi)*skew+(1-np.cos(phi))*(skew@skew))
    relative=sum(terms.values())
    np.testing.assert_allclose(body+relative,foot_z[i,:,1],atol=1e-6,rtol=0)
    for h in range(49):
        parts.append(dict(role=r,k=h+354,age=h+354-entry[i],trunk=body[h],
            **{key:value[h] for key,value in terms.items()},relative=relative[h],foot=foot_z[i,h,1]))
    features[r]=dict(body_z=body,momentum_spin=external,leg_left=joint[:,:5].sum(1),leg_right=joint[:,9:].sum(1),
        head=joint[:,5:9].sum(1),foot_left=foot_z[i,:,0],foot_right=foot_z[i,:,1])
    for h,side in enumerate(['L','R']):
        for j,coordinate in enumerate('xyz'):
            features[r][side+'_'+coordinate+'_mm']=(ankle[i,:,h,j]-com[i,:,j])*1000
    for j in [0,1,2,4,9,10,11,13]:
        features[r][joints[j]+'_target']=np.degrees(u[i,:,j])
        features[r][joints[j]+'_actual']=np.degrees(q[i,:,j+7])
    for j in range(49):
        samples.append(dict(role=r,k=j+354,age=j+354-entry[i],H_z=H[i,j,2],delta_H_z=H[i,j+1,2]-H[i,j,2] if j<48 else '',
            **{key:arr[j] for key,arr in features[r].items()}))
table(out/'motion.csv',samples)
table(out/'spin.csv',parts)
onsets=[]
for clock in ('step','entry'):
    starts=np.array([355]*4 if clock=='step' else entry)
    for feat in features[roles[0]]:
        limit=1 if feat.endswith('_mm') else .5 if feat.endswith(('_target','_actual')) else .1
        a,b,c,d=[features[r][feat][k-354:k-354+47] for r,k in zip(roles,starts)]
        diff=np.maximum(0,np.minimum(c,d)-np.maximum(a,b))+np.minimum(0,np.maximum(c,d)-np.minimum(a,b))
        for scale in [.5,1.,2.]:
            first=next((j for j in range(45) if min(diff[j:j+3])>=limit*scale or max(diff[j:j+3])<=-limit*scale),None)
            onset=lambda i:int(starts[i]+first) if first is not None else ''
            onsets.append(dict(clock=clock,metric=feat,scale=scale,threshold=limit*scale,local=onset(0),batch_a=onset(2),batch_b=onset(3),
                gap=diff[first] if first is not None else ''))
table(out/'onsets.csv',onsets)
print('Verified',len(samples),'states and',len(onsets),'timing tests')
