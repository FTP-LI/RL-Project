"""Offline head clearance sensitivity. --geometry produces the compact local transforms with MuJoCo."""
from pathlib import Path
import numpy as np,sys,csv,hashlib,json
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/stand-feedback-sensitivity'
cfg=json.loads((base/'configs/experiments/stand_feedback_sensitivity.json').read_bytes())
for name,h in cfg['files'].items():
    data=(base/name).read_bytes()
    assert hashlib.sha256(data if name.endswith('.npz') else data.replace(b'\r\n',b'\n')).hexdigest()==h,name
def rows(path):
    with path.open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(name,data):
    path=out/name
    if '--write' in sys.argv:
        with path.open('w',newline='',encoding='utf8') as f:
            a=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            a.writeheader();a.writerows(data)
    for old,new in zip(rows(path),data,strict=True):
        assert old.keys()==new.keys()
        for k,v in new.items():
            if isinstance(v,(float,np.floating)):assert abs(float(old[k])-v)<1e-6,(name,k)
            else:assert str(v)==old[k],(name,k)
clock=[r for r in rows(out.parent/'stand-packet-clock/clock.csv') if r['age_ms']=='0']
timeline=rows(out.parent/'stand-contact-timing/timing.csv')
cols=['role','world','k','contact','entry','through_entry']
assert len(timeline)==len(clock)==783
assert all(x[k]==y[k] for x,y in zip(clock,timeline) for k in cols)
truth=np.array([int(x['contact']) for x in clock],bool)
with np.load(out.parent/'rise-turn-at-428/turn.npz') as f:
    q=f['q'].astype(float).reshape(9,-1,21);v=f['v'].astype(float).reshape(9,-1,20)
with np.load(out.parent/'rise-contact-refresh/mesh.npz') as f:mesh=f['vertices']
step=2*np.pi/json.loads((base/'configs/experiments/stand_servo_resolution.json').read_bytes())['M_N']
seq=np.arange(783)
t=5*(1+seq%87)
path=seq//87
target=q[path,t]
assert len(np.unique(path))==9
# Fix torso height to isolate orientation and joint errors. Share the exact rounded joint inputs between all arms.
def joints(age):
    assert age%4==0 and 0<=age<=16
    return np.rint(q[path,t-age//4,7:]/step)*step
def local_geometry():
    f=out/'local.npz'
    angles=np.stack([joints(age) for age in range(0,17,4)])
    if '--geometry' in sys.argv:
        import mujoco as mj
        model=base/'records/evaluations/rise-head-free-streak/selected-first/pivot-journal/native-planner.mjb'
        assert hashlib.sha256(model.read_bytes()).hexdigest()==cfg['model_sha256']
        m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m)
        g=m.geom('robot/head_collision').id
        matrices=[]
        for a in angles.reshape(-1,14):
            d.qpos[:]=np.r_[0,0,0,1,0,0,0,a]
            mj.mj_fwdPosition(m,d)
            matrices.append(np.column_stack((d.geom_xpos[g],d.geom_xmat[g].reshape(3,3))))
        np.savez_compressed(f,angles=angles,transforms=np.array(matrices).reshape(5,783,3,4))
    with np.load(f) as z:
        np.testing.assert_allclose(z['angles'],angles,atol=1e-12,rtol=0)
        m=z['transforms']
    np.testing.assert_allclose(np.linalg.det(m[:,:,:,1:]),1.,atol=1e-10)
    return m
mat=local_geometry()
def rotate(a,delta):
    a=a/np.linalg.norm(a,axis=1,keepdims=True)
    half=np.linalg.norm(delta,axis=1,keepdims=True)/2
    b=.5*np.sinc(half/np.pi)*delta
    return np.column_stack([a[:,:1]*np.cos(half)-(a[:,1:]*b).sum(1,keepdims=True),
             a[:,:1]*b+np.cos(half)*a[:,1:]+np.cross(a[:,1:],b)])
def estimate(transit=4,extra=0,axis=0,deg=0):
    sample=t-transit//4
    assert np.all(sample>=0)
    old=q[path,sample,3:7]
    delta=np.zeros((783,3));delta[:,axis]=np.radians(deg)
    orient=rotate(rotate(old,delta),v[path,sample,3:6]*(cfg['estimate_ms']/1000))
    w,x,y,z=orient.T
    vertical=np.column_stack([2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)])
    head=np.einsum('ij,ijk->ik',vertical,mat[(transit+extra)//4,seq])
    return (target[:,2]+head[:,0]+np.array([(mesh@u).min() for u in head[:,1:]]))*1e6
gaps={'base':estimate()}
np.testing.assert_allclose(gaps['base'],[float(x['imu']) for x in clock],atol=.05,rtol=0)
for i,axis in enumerate(cfg['axis']):
    for err in cfg['errors_deg']:gaps[f'{axis}{err:+.1f}']=estimate(axis=i,deg=err)
for extra in cfg['joint_extra_ms']:gaps[f'joint{extra}']=estimate(extra=extra)
for t0 in cfg['transit_ms']:
    if t0!=4:gaps[f'transit{t0}']=estimate(transit=t0)
for phase in range(3):
    tr=np.array(cfg['transit_ms'])[(seq%87+phase)%3]
    gaps[f'jitter{phase}']=estimate(transit=tr)
    np.testing.assert_allclose(gaps[f'jitter{phase}'],np.choose(tr//4,[gaps['transit0'],gaps['base'],gaps['transit8']]),atol=1e-7)
masks={'all':np.ones(len(seq),bool)}
for key in ['through_entry','entry']:masks[key]=np.array([int(x[key]) for x in clock],bool)
assert [int(m.sum()) for m in masks.values()]==[783,62,9]
assert (truth&masks['through_entry']).sum()==39 and not (truth&masks['entry']).any()
summary=[]
for label,use in masks.items():
    for name,gap in gaps.items():
        guess=gap<0
        flip=guess!=(gaps['base']<0)
        summary.append(dict(scope=label,case=name,n=int(use.sum()),touch=int((truth&use).sum()),
              missed=int((truth&use&~guess).sum()),false_contact=int((~truth&use&guess).sum()),
              changed=int((flip&use).sum()),corrected=int((flip&use&(truth==guess)).sum()),
              broken=int((flip&use&(truth!=guess)).sum()),median_shift_um=float(np.median(np.abs(gap[use]-gaps['base'][use])))))
        if label=='through_entry':print(name,*list(summary[-1].values())[4:9])
save('windows.csv',[{**{k:r[k] for k in cols},'ideal':float(r['ideal']),**{name:x[i] for name,x in gaps.items()}} for i,r in enumerate(clock)])
save('summary.csv',summary)
print('Verified',len(gaps),'cases on',len(clock),'states, including',int(masks['through_entry'].sum()),'entry-window samples')
