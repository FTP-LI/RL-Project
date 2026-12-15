"""Measure the signed separation at the actual collision vertices, without a dynamics step."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-contact-phase'
cfg=json.loads((base/'configs/experiments/rise_contact_phase.json').read_bytes())
src=base/cfg['source']
def check(f,h):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h,f
    return f
check(base/'records/experiments/rise-contact-phase/protocol.md',cfg['protocol_sha256'])
ref=json.loads(check(src/'receipt.json',cfg['source_sha256']).read_bytes())
pair='--pair' in sys.argv
if pair:
    out=base/'records/reports/rise-contact-pair'
    protocol=json.loads((base/'configs/experiments/rise_contact_pair.json').read_bytes())
    assert protocol['parent_hash']==cfg['source_sha256'] and protocol['model_hash']==cfg['model_sha256']
    src=out
    ref=json.loads((out/'receipt.json').read_bytes())
    assert ref['parent']==protocol['parent_hash']
parts=['head','left_foot','right_foot']
data={t:dict(np.load(check(src/(t+'.npz'),h))) for t,h in ref['traces'].items()}
blocks=[];keys=[]
for t,z in data.items():
    for j,arm in enumerate(ref['snapshots'][t]['order']):
        # Rows are inputs at the start of a solver interval. Keep its end separate.
        a=z['sub'][j]
        qv=np.column_stack((z['q'][j],z['v'][j]))
        nextq=qv[z['ticks'][j,4::5]+1-ref['snapshots'][t]['clock']]
        post=np.vstack((a[1:,:41],nextq[-1]))
        post[4::5]=nextq
        np.testing.assert_array_equal(post[:,19],a[:,45])
        np.testing.assert_array_equal(post[:,39],a[:,46])
        if pair:
            np.testing.assert_array_equal(post[:,10],a[:,54])
            np.testing.assert_array_equal(post[:,30],a[:,55])
        keys.append(t+'-'+arm)
        blocks.append(np.stack([a[:,:41],post],axis=1))
states=np.stack(blocks).astype(float)
def export():
    import mujoco as mj
    from scipy.spatial import ConvexHull
    m=mj.MjModel.from_binary_path(str(check(base/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb',cfg['model_sha256'])))
    d=mj.MjData(m)
    assert m.geom(0).type[0]==mj.mjtGeom.mjGEOM_PLANE and m.geom(0).pos[2]==0
    ids=[m.geom('robot/'+part+'_collision').id for part in parts]
    d.qpos[:]=np.r_[0,0,0,1,0,0,0,np.zeros(14)]
    mj.mj_fwdPosition(m,d)
    joints=[m.joint('robot/'+n).id for n in ref['names']]
    assert list(m.jnt_qposadr[joints])==list(range(7,21))
    axes=d.xaxis[joints].copy();anchors=d.xanchor[joints].copy()
    info={};vertices=[]
    for part,geo in zip(parts,ids):
        idx=m.geom_dataid[geo];off=m.mesh_vertadr[idx]
        points=m.mesh_vert[off:off+m.mesh_vertnum[idx]].astype(float)
        points=points[ConvexHull(points).vertices]
        vertices.append(points)
        info[part]=d.geom_xpos[geo]+points@d.geom_xmat[geo].reshape(3,3).T
        print(part,len(points),m.geom_margin[geo],m.geom_gap[geo])
    checks=[]
    jac=np.zeros((3,m.nv))
    for s in states.reshape(-1,41):
        d.qpos[:]=s[:21]
        mj.mj_normalizeQuat(m,d.qpos)
        mj.mj_fwdPosition(m,d)
        row=[]
        for geo,pts in zip(ids,vertices):
            rot=d.geom_xmat[geo].reshape(3,3)
            xyz=d.geom_xpos[geo]+rot@pts[(pts@rot[2]).argmin()]
            mj.mj_jac(m,d,jac,None,xyz,m.geom_bodyid[geo])
            row.append([xyz[2],jac[2]@s[21:]])
        checks.append(row)
    np.savez_compressed(out/'geometry.npz',model=cfg['model_sha256'],axes=axes,anchors=anchors,
        keys=keys,check=np.array(checks).reshape(*states.shape[:-1],3,2),**info)
if '--export' in sys.argv:export()
def reconstruct():
    g=dict(np.load(out/'geometry.npz'))
    assert g['model']==cfg['model_sha256'] and list(g['keys'])==keys
    arr=states.reshape(-1,41)
    q=arr[:,:21];v=arr[:,21:]
    w,x,y,z=(q[:,3:7]/np.linalg.norm(q[:,3:7],axis=-1)[:,None]).T
    up=np.column_stack((2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)))
    rows=[]
    for part,group in zip(parts,[range(5,9),range(5),range(9,14)]):
        height=q[:,2].copy();normal=up.copy()
        stack=[]
        for j in group:
            axis=g['axes'][j];anchor=g['anchors'][j]
            sn=np.sin(q[:,7+j])[:,None];cs=np.cos(q[:,7+j])[:,None]
            new=normal*cs+np.cross(normal,axis)*sn+(normal@axis)[:,None]*axis*(1-cs)
            height+=(normal-new)@anchor
            stack.append((j,axis,anchor,normal,sn,cs));normal=new
        pts=g[part]
        ix=np.concatenate([(block@pts.T).argmin(1) for block in np.array_split(normal,64)])
        xyz=pts[ix]
        gap=height+(xyz*normal).sum(1)
        vel=np.zeros((len(arr),len(group)))
        for jj,(j,axis,anchor,normal,sn,cs) in reversed(list(enumerate(stack))):
            p=xyz-anchor
            offset=p*cs+np.cross(axis,p)*sn+(p@axis)[:,None]*axis*(1-cs)
            vel[:,jj]=(normal*np.cross(axis,offset)).sum(1)*v[:,6+j]
            xyz=offset+anchor
        angular=(np.cross(v[:,3:6],xyz)*up).sum(1)
        vh=v[:,2]+angular+vel.sum(1)
        row=np.column_stack((gap,vh,v[:,2],angular,vel,ix))
        shape=(*states.shape[:-1],row.shape[-1])
        row=row.reshape(shape)
        np.testing.assert_allclose(row[...,0],g['check'][...,len(rows),0],atol=2e-9,rtol=0)
        np.testing.assert_allclose(row[...,1],g['check'][...,len(rows),1],atol=2e-7,rtol=0)
        rows.append(row)
    return rows
if __name__=='__main__':
    values=reconstruct()
    print('Verified',np.prod(states.shape[:-1])*3,'heights and point velocities against native geometry.')
