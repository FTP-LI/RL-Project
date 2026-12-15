"""Audit archived contacts against measured foot poses. No dynamics, no policy calls."""
from pathlib import Path
import csv,io,json,sys,hashlib
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-sole-patch'
cfg=json.loads((base/'configs/experiments/rise_sole_patch.json').read_bytes())
def load(f,h):
    b=f.read_bytes()
    assert hashlib.sha256(b).hexdigest()==h,f
    return b
load(base/'records/experiments/rise-sole-patch/protocol.md',cfg['protocol_sha256'])
ankle='--ankle' in sys.argv
archive=out
if ankle:
    out=archive.parent/'rise-patch-pair'
    src=out
    pin=json.loads((base/'configs/experiments/rise_patch_pair.json').read_bytes())
    assert pin['model_hash']==cfg['model_sha256']
    cfg['source_sha256']=hashlib.sha256((src/'receipt.json').read_bytes()).hexdigest()
else:src=base/cfg['source']
ref=json.loads(load(src/'receipt.json',cfg['source_sha256']))
names=ref['names'][:5]
assert names==['left_hip_yaw','left_hip_roll','left_hip_pitch','left_knee','left_ankle']
def emit(name,rows):
    buf=io.StringIO();w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    w.writeheader()
    for r in rows:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
tags=['439','677','223','465']
data={t:dict(np.load(io.BytesIO(load(src/(t+'.npz'),ref['traces'][t])))) for t in tags}
def rot(q):
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
       [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def export():
    import mujoco as mj
    from scipy.spatial import ConvexHull
    source=base/cfg['model']
    load(source,cfg['model_sha256'])
    m=mj.MjModel.from_binary_path(str(source));d=mj.MjData(m)
    geo=m.geom('robot/left_foot_collision').id
    mesh=m.geom_dataid[geo];off=m.mesh_vertadr[mesh]
    points=m.mesh_vert[off:off+m.mesh_vertnum[mesh]].astype(float)
    d.qpos[:]=np.r_[0,0,0,1,0,0,0,np.zeros(14)]
    mj.mj_fwdPosition(m,d);R=d.geom_xmat[geo].reshape(3,3).copy()
    neutral=points@R.T
    hull=ConvexHull(neutral)
    tri=neutral[hull.simplices]
    score=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    up=-hull.equations[np.argmax(score*(hull.equations[:,2]<-.95)),:3]
    x=np.array([1.,0,0]);x-=up*x.dot(up);x/=np.linalg.norm(x)
    frame=np.stack([x,np.cross(up,x),up],-1)
    pts=neutral@frame
    surface=pts[pts[:,2]<pts[:,2].min()+1e-5]
    lo,hi=surface.min(0),surface.max(0)
    origin=(lo+hi)/2
    ids=[m.joint('robot/'+n).id for n in names]
    assert m.jnt_qposadr[ids].tolist()==list(range(7,12))
    axes=d.xaxis[ids].copy();anchors=d.xanchor[ids].copy()
    zero=d.geom_xpos[geo]+frame@origin
    checks=[]
    for t in tags:
        for q in data[t]['q'][:,:11].reshape(-1,21):
            d.qpos[:]=q
            mj.mj_normalizeQuat(m,d.qpos);mj.mj_fwdPosition(m,d)
            orient=d.geom_xmat[geo].reshape(3,3)@R.T@frame
            checks.append(np.column_stack([d.geom_xpos[geo]+orient@origin,orient]))
    np.savez_compressed(out/'sole.npz',axes=axes,anchors=anchors,zero=zero,frame=frame,span=hi-lo,
           check=checks,points=pts-origin,model=cfg['model_sha256'])
if '--export' in sys.argv:
    assert not ankle
    export()
geom=dict(np.load(archive/'sole.npz'))
assert str(geom['model'])==cfg['model_sha256']
axes,anchors,frame=[geom[x] for x in ('axes','anchors','frame')]
L,W=geom['span'][:2]
def place(root,joints):
    R=rot(root[3:7]);p=root[:3].copy()
    for a,b,angle in zip(axes,anchors,joints):
        x,y,z=a
        cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        mat=np.eye(3)+np.sin(angle)*cross+(1-np.cos(angle))*(cross@cross)
        p+=R@(b-mat@b)
        R=R@mat
    return np.column_stack([p+R@geom['zero'],R@frame])
def gap(pose):
    return np.array([pose[2,1]*L,pose[2,2]*W,pose[2,0]])*1000
def group(pose,points):
    local=(points-pose[:,0])@pose[:,1:]
    return np.array([('front' if x>0 else 'rear')+('_outer' if y>0 else '_inner') for x,y,z in local],dtype='U16'),local
controls=[];feet=[];corners=[];pairs=[];index=0
keys=['front_inner','front_outer','rear_inner','rear_outer']
for t in tags:
    d=data[t]
    for j,arm in enumerate(ref['order']):
        q=d['q'][j,:11].astype(float)
        poses=[place(a[:7],a[7:12]) for a in q]
        if not ankle:np.testing.assert_allclose(poses,geom['check'][index:index+11],atol=1e-9,rtol=0)
        else:
            np.testing.assert_allclose(poses[0],geom['check'][index],atol=1e-9,rtol=0)
            np.testing.assert_array_equal(d['joints'][j,::5],q[:10])
        index+=11
        for i,pose in enumerate(poses):
            a,b,c=gap(pose)
            ctrl=dict(tag=t,arm=arm,ms=i*20,k=ref['snapshots'][t]['clock']+i,
               front_minus_rear=a,outer_minus_inner=b,center=c,
               lowest=(geom['points']@pose[2,1:]).min()*1000+c)
            for n,name in enumerate(names):
                ctrl[name]=q[i,7+n]
                ctrl[name+'_target']=d['received'][j,i,n] if i<10 else ''
            controls.append(ctrl)
        for i,root in enumerate(d['sub'][j,:,:7].astype(float)):
            k=i//5
            raw=d['contacts'][j,i,:int(d['count'][j,i])].astype(float)
            r=raw[raw[:,0]==2];pos=r[:,1:4];force=r[:,4:7]
            assert np.all(force[:,2]>0)
            armvec=pos-d['com'][j,i]
            torque=np.cross(armvec,force)[:,2]+r[:,9]
            # Use the same measured base for both joint-angle readings.
            old,new=[place(root,q[u,7:12]) for u in (k,k+1)]
            if ankle:
                pose=place(root,d['joints'][j,i,7:12])
                np.testing.assert_array_equal(root,d['joints'][j,i,:7])
                old=new=pose
            labels,local=group(old,pos);other,_=group(new,pos)
            # An exact boundary uses its own pose. Keep a disagreement flag for auditing.
            same=(labels==other)|(i%5==0)
            diff=pos[:,None,:2]-pos[None,:,:2]
            width=np.linalg.norm(diff,axis=2).max()*1000 if len(r) else ''
            norm=force[:,2].sum()
            ms=(i+1)*4
            row=dict(tag=t,arm=arm,ms=ms,count=len(pos),width=width,normal=norm,
                 joint_sample='exact' if ankle or i%5==0 else 'bracket',uncertain=int(sum(~same)),
                 impulse=4*torque.sum(),free=4*r[:,9].sum())
            if ankle:
                row['front_minus_rear'],row['outer_minus_inner'],row['center']=gap(old)
                for n,key in enumerate(names):row[key]=d['joints'][j,i,7+n]
            horizontal=old[:2,1]/np.linalg.norm(old[:2,1])
            basis=np.column_stack([horizontal,[-horizontal[1],horizontal[0]]])
            for name in keys+['unassigned']:
                mask=((labels==name)&same) if name!='unassigned' else ~same
                row[name+'_N']=force[mask,2].sum()
                row[name+'_J']=4*torque[mask].sum()
            assert abs(sum(row[n+'_N'] for n in keys+['unassigned'])-norm)<1e-8
            for m in range(len(r)):
                f=force[m,:2]@basis
                corners.append(dict(tag=t,arm=arm,ms=ms,zone=labels[m] if same[m] else 'unassigned',
                    start=labels[m],end=other[m],x_mm=local[m,0]*1000,y_mm=local[m,1]*1000,
                    force_forward=f[0],force_out=f[1],normal=force[m,2],impulse=4*torque[m]))
            feet.append(row)
    for a,b in ((0,1),(3,2)):
        for i in range(11):
            before,after=d['q'][[a,b],i].astype(float)
            def height(q):return gap(place(q[:7],q[7:12]))
            diff=height(after)-height(before)
            # Split finite changes symmetrically, reversing all factors in the second pass.
            terms=np.zeros((6,3))
            for order in [range(6),reversed(range(6))]:
                tmp=before.copy()
                for n in order:
                    start=height(tmp);sl=slice(0,7) if not n else 6+n
                    tmp[sl]=after[sl]
                    terms[n]+=(height(tmp)-start)/2
            np.testing.assert_allclose(terms.sum(0),diff,atol=1e-9)
            row=dict(tag=t,rep=ref['order'][a][-1],ms=i*20,front=diff[0],outer=diff[1],center=diff[2])
            for key,term in zip(['base',*names],terms):
                for name,v in zip(['front','outer','center'],term):row[key+'_'+name]=v
            pairs.append(row)
assert index==176 and len(feet)==800 and len(pairs)==88
for name,rows in [('poses',controls),('feet',feet),('zones',corners),('geometry_pairs' if ankle else 'pairs',pairs)]:emit(name,rows)
print('Verified',index,'foot poses,',len(feet),'solves,',len(corners),'points,',sum(x['uncertain'] for x in feet),'unassigned')
print('zero frame',frame[:,2],L,W)
