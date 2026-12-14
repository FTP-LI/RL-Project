"""Rebuild jaw clearance from recorded pre-solve poses. Trace the unmodified pitch limit."""
import numpy as np,hashlib,json,sys,csv
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-head-boundary'
cfg=json.loads((root/'configs/experiments/rise_head_boundary.json').read_bytes())
src=out.parent/cfg['source']
for name,digest in cfg['files'].items():
    raw=(root/name).read_bytes()
    assert hashlib.sha256(raw if name.endswith('npz') else raw.replace(b'\r\n',b'\n')).hexdigest()==digest
with np.load(src/'pairs.npz') as z:s=dict(z)
with np.load(out.parent/'rise-contact-refresh/mesh.npz') as z:xyz=z['vertices']
with np.load(src/'blend.npz') as z:p=z['pack'].astype(float);bounds=z['limits'][2]
def read(f):
    with f.open() as h:return list(csv.DictReader(h))
def save(name,data):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
            w.writeheader();w.writerows(data)
    for a,b in zip(read(out/name),data,strict=True):
        for k,v in b.items():
            if isinstance(v,float):assert abs(float(a[k])-v)<1e-6
            else:assert a[k]==str(v)
file=out/'matrices.npz'
if '--geometry' in sys.argv:
    import mujoco as mj
    model=root/'records/evaluations'/src.name/'selected-first/pivot-journal/native-planner.mjb'
    assert hashlib.sha256(model.read_bytes()).hexdigest()==cfg['model_sha256']
    m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m);g=m.geom('robot/head_collision').id
    mesh=m.mesh(m.geom_dataid[g]);i=mesh.vertadr[0]
    np.testing.assert_array_equal(xyz,m.mesh_vert[i:i+mesh.vertnum[0]])
    assert m.geom_pos[0,2]==0 and m.geom_type[0]==mj.mjtGeom.mjGEOM_PLANE
    mats=[]
    for q in s['pre_qpos'].reshape(-1,21):
        d.qpos[:]=q
        mj.mj_normalizeQuat(m,d.qpos);mj.mj_fwdPosition(m,d)
        mats.append(np.r_[d.geom_xpos[g,2],d.geom_xmat[g,6:]])
    np.savez_compressed(file,mat=np.array(mats).reshape(3,130,3,4))
with np.load(file) as z:mat=z['mat']
np.testing.assert_allclose(np.linalg.norm(mat[...,1:],axis=-1),1,atol=1e-9)
gap=1e6*(mat[...,0]+np.array([(xyz@n).min() for n in mat[...,1:].reshape(-1,3)]).reshape(3,130,3))
loads=s['post_bw'][...,1]
gates=read(src/'gate.csv');index={(r['role'],int(r['world']),int(r['k'])):j for j,r in enumerate(gates)}
data=[];start=[];pitch=[]
for j,w in enumerate(s['worlds']):
    diff=abs(loads[0,:,j]-loads[1,:,j])
    cross=np.flatnonzero(diff>cfg['minimum_bw'])
    for i,role in enumerate(s['roles']):
        for t in range(130):
            k=342+t//5
            x=dict(world=w,role=role,solve=t,ms=t*4,k=k,gap_um=float(gap[i,t,j]),
                   change_um=float(gap[i,t,j]-gap[i,t-1,j]) if t else '',
                   head_bw=float(loads[i,t,j]),constraints=int(s['nefc'][i,t,j]),
                   iterations=int(s['solver_niter'][i,t,j]),controller_head=gates[index[role,w,k]]['contact'] if t%5==0 else '')
            data.append(x)
            if len(cross) and -2<=t-cross[0]<=2:start.append(x)
        if w!=677:continue
        entry=next(int(r['entry']) for r in read(src/'handoff.csv') if int(r['world'])==w and r['role']==role)
        for k in range(entry,entry+25):
            pos=index[role,w,k]
            prev,sent,motor,ref,plan,old,path,request=p[pos,:,2]
            alpha=float(gates[pos]['alpha'])
            mix=path+alpha*(request-path);needed=np.clip(mix,*bounds)-prev
            reach=prev+np.clip(needed,-cfg['slew'],cfg['slew'])
            assert abs(reach-motor)<1e-6
            pitch.append(dict(role=role,k=k,prev=prev,path=path,request=request,alpha=alpha,
              path_delta=path-prev,request_delta=request-prev,required=needed,headroom=cfg['slew']-abs(needed),
              limited=int(abs(needed)>cfg['slew']),motor=motor))
save('jaw.csv',data);save('crossings.csv',start);save('pitch.csv',pitch)
print('Checked',len(data),'jaw poses,',len(start),'event frames and',len(pitch),'hip commands')

mismatch=[r for r in data if (r['gap_um']<0)!=(r['head_bw']>0)]
samples=[r for r in data if r['controller_head']!='']
assert all(int(r['controller_head'])==(r['head_bw']>0) for r in samples)
assert len(samples)==234 and len(mismatch)==3
save('exceptions.csv',mismatch)
for role in s['roles']:
    assert [r['k'] for r in pitch if r['role']==role and r['limited']]==list(range(350,372))
print('Verified',len(samples),'decision signals,',len(mismatch),'gap discrepancies and 22 consecutive limited commands per arm')
