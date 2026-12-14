import csv,hashlib,io,json,sys
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-sole-tilt'
plan=json.loads((base/'configs/experiments/rise_sole_tilt.json').read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(base/'records/experiments/rise-sole-tilt/protocol.md')==plan['protocol_sha256']
def save(file,rows):
    stream=io.StringIO()
    w=csv.DictWriter(stream,list(rows[0]),lineterminator=chr(10))
    w.writeheader()
    for row in rows:
        w.writerow({k:f'{v:.8f}' if isinstance(v,float) else v for k,v in row.items()})
    if '--write' in sys.argv:(out/file).write_text(stream.getvalue(),encoding='utf8',newline='')
    assert (out/file).read_text(encoding='utf8')==stream.getvalue()

def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def up(q):
    a,b,c,d=unit(q).T
    return np.stack([2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)],axis=-1)
def rotate(q,x):
    a,*r=unit(q)
    return x+2*np.cross(r,a*x+np.cross(r,x))
def angle(u):return np.degrees(np.arctan2(np.linalg.norm(u[:,:2],axis=1),u[:,2]))
def rate(u,w):
    assert np.linalg.norm(u[:,:2],axis=1).min()>1e-9
    return np.degrees(-np.cross(u,w)[:,2]/np.linalg.norm(u[:,:2],axis=1))

def extract(joints):
    import mujoco as mj
    from scipy.spatial import ConvexHull
    source=base/'records/evaluations/rise-head-free-streak/selected-first/pivot-journal/native-planner.mjb'
    assert sha(source)==plan['model_sha256']
    m=mj.MjModel.from_binary_path(str(source));d=mj.MjData(m)
    d.qpos[:]=np.r_[0.,0.,0.,1.,0.,0.,0.,np.zeros(14)]
    mj.mj_fwdPosition(m,d)
    local={};output={'angles':joints}
    for foot in ('left','right'):
        geom=m.geom('robot/'+foot+'_foot_collision').id
        mesh=m.geom_dataid[geom]
        assert mesh>=0
        first=m.mesh_vertadr[mesh];size=m.mesh_vertnum[mesh]
        pts=m.mesh_vert[first:first+size].astype(float)
        R=d.geom_xmat[geom].reshape(3,3).copy()
        neutral=pts@R.T
        hull=ConvexHull(neutral)
        tri=neutral[hull.simplices]
        score=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
        bottom=np.flatnonzero(hull.equations[:,2]<-.95)
        normal=-hull.equations[bottom[np.argmax(score[bottom])],:3]
        local[foot]=geom
        output[foot+'_normal']=R.T@normal
        output[foot+'_mesh']=pts
        output[foot]=np.zeros((len(joints),3,4))
    for i,q in enumerate(joints):
        d.qpos[7:]=q
        mj.mj_fwdPosition(m,d)
        for foot,geom in local.items():
            output[foot][i]=np.column_stack([d.geom_xpos[geom],d.geom_xmat[geom].reshape(3,3)])
    np.savez_compressed(out/'feet.npz',**output)

labels=[];samples=[];truth=[];velocity=[];flags=[];target=[]
for dataset,h in plan['sources'].items():
    src=out.parent/dataset
    meta=json.loads((src/'receipt.json').read_bytes())
    assert sha(src/'states.npz')==meta['packet_hash']==h
    with np.load(src/'states.npz') as z:data=dict(z)
    arms=sorted(meta['scenes']) if 'scenes' in meta else meta.get('order',['original-a','original-b','pitch'])
    for world in plan['worlds'] if dataset=='rise-pitch-repeat' else [297]:
        i=meta['worlds'].index(world)
        for j,name in enumerate(arms):
            if 'scenes' in meta:
                get=lambda key:data[name+'_'+key]
                first=int(get('k')[0])
            else:
                get=lambda key:data[key][j]
                first=349
            for k in range(376 if first<=372 else 396,401):
                n=k-first
                labels.append(dict(dataset=dataset,world=world,scene=name,k=k,window='early' if k<396 else 'lead'))
                samples.append(get('obs')[n,i,:20])
                truth.append(get('q')[n,i,3:7]);velocity.append(get('v')[n,i,3:6])
                flags.append(get('feet')[n,i]);target.append(get('q')[n,i,7:])
samples=np.array(samples,dtype=float)
joints=samples[:,6:20]+plan['home']
assert np.abs(joints-np.array(target)).max()<.01001
assert len(samples)==1715
if '--geometry' in sys.argv:extract(joints)
with np.load(out/'feet.npz') as z:local=dict(z)
np.testing.assert_array_equal(joints,local['angles'])
def normal(foot):
    return unit(local[foot][:,:,1:]@local[foot+'_normal'])
L,R=normal('left'),normal('right')
mid=unit(L+R)
def bottom(foot):
    proj=np.einsum('ij,ijk->ik',mid,local[foot])
    return 1000*(proj[:,0]+np.array([(local[foot+'_mesh']@v).min() for v in proj[:,1:]]))
gap=bottom('left')-bottom('right')
angle_diff=np.degrees(np.arccos(np.clip((L*R).sum(-1),-1,1)))
mask=(abs(gap)<=plan['height_mm'])&(angle_diff<=plan['angle_deg'])
raw=unit(-samples[:,3:6])
new=np.where(mask[:,None],mid,raw)
measured=rate(raw,samples[:,:3]);changed=rate(new,samples[:,:3])
truth=up(np.array(truth,dtype=float));actual=rate(truth,np.array(velocity,dtype=float))
err=np.abs(actual-measured);err2=np.abs(actual-changed)
wrong=np.sign(actual)!=np.sign(measured)
wrong2=np.sign(actual)!=np.sign(changed)
count=np.sum(flags,axis=1)
rows=[dict(**l,feet=count[i],angle=angle_diff[i],gap_mm=gap[i],used=int(mask[i]),
           tilt_true=angle(truth)[i],tilt_raw=angle(raw)[i],tilt_used=angle(new)[i],
           actual=actual[i],original=measured[i],candidate=changed[i]) for i,l in enumerate(labels)]
save('frames.csv',rows)
checks=[]
eligible=True
for window in ('lead','early'):
    for group in ['all','others','none','single','both',*map(str,plan['worlds'])]:
        select=np.array([l['window']==window and (group=='all' or (group=='others' and l['world']!=297) or
                         group==str(l['world']) or group==('none','single','both')[count[i]]) for i,l in enumerate(labels)])
        if not select.any():continue
        pair=int((select&mask).sum())
        a,b=int(wrong[select].sum()),int(wrong2[select].sum())
        m,n=err[select].mean(),err2[select].mean()
        if window=='lead':
            if group in ('297','others'):eligible &= a>b and m>n
            if group.isdigit():eligible &= b<=a
        checks.append(dict(window=window,group=group,n=int(select.sum()),changed=pair,orig_wrong=a,new_wrong=b,
                           orig_mae=m,new_mae=n,corrected=int((select&wrong&~wrong2).sum()),added=int((select&~wrong&wrong2).sum())))
save('summary.csv',checks)
focus,=[r for r in rows if r['dataset']=='rise-hip-trial' and r['scene']=='p3-cap' and r['k']==397]
eligible &= focus['candidate']<0
print('Verified 1715 foot orientations and decisions; eligible:',bool(eligible))

# A separate diagnostic. Two distinct lowest vertices may share a contact plane
# even when the nominal sole normals differ. Never feed this into the controller.
def vertex(foot,i,u):
    m=local[foot][i]
    pts=local[foot+'_mesh']
    return m[:,0]+m[:,1:]@pts[np.argmin(pts@(m[:,1:].T@u))]

estimated=[];details=[]
for i,l in enumerate(labels):
    u=raw[i].copy()
    for attempt in range(9):
        diff=vertex('left',i,u)-vertex('right',i,u)
        residual=1000*float(diff@u)
        if attempt==0:initial=residual
        if abs(residual)<.01 or attempt==8:break
        assert diff@diff>1e-10
        u=unit(u-diff*(diff@u)/(diff@diff))
    success=abs(residual)<.01
    estimated.append(u if success else raw[i])
    details.append(dict(**l,feet=count[i],initial_mm=initial,residual_mm=residual,iterations=attempt,solved=int(success)))
pred=rate(np.array(estimated),samples[:,:3])
new_wrong=np.sign(pred)!=np.sign(actual)
for i,r in enumerate(details):
    r.update(actual=actual[i],observed=measured[i],equal=pred[i])
save('equal.csv',details)
groups=[]
for window in ('lead','early'):
    for feet in ('both','single','none','all'):
        for group in ['all',*map(str,plan['worlds'])]:
            pos=np.array([l['window']==window and (group=='all' or str(l['world'])==group) and
                          (feet=='all' or feet==('none','single','both')[count[i]]) for i,l in enumerate(labels)])
            if not pos.any():continue
            groups.append(dict(window=window,contact=feet,world=group,n=int(pos.sum()),
                  solved=sum(x['solved'] for i,x in enumerate(details) if pos[i]),
                  before=int(wrong[pos].sum()),after=int(new_wrong[pos].sum()),
                  before_mae=err[pos].mean(),after_mae=np.abs(actual[pos]-pred[pos]).mean(),
                  fixed=int((pos&wrong&~new_wrong).sum()),added=int((pos&~wrong&new_wrong).sum())))
save('equal_summary.csv',groups)
print('Verified 1715 sole comparisons,',len(groups),'contact strata and',sum(r['solved'] for r in details),'equal-height projections')

from itertools import product
axis=np.array(estimated)
bounds=plan['gyro_bound']
assert bounds==.06
radius=np.degrees(bounds*np.abs(axis[:,:2]).sum(1)/np.linalg.norm(axis[:,:2],axis=1))
corners=np.array([rate(axis,samples[:,:3]+bounds*np.array(sign)) for sign in product((-1,1),repeat=3)])
np.testing.assert_allclose(corners.min(0),pred-radius,rtol=0,atol=1e-9)
np.testing.assert_allclose(corners.max(0),pred+radius,rtol=0,atol=1e-9)
uncertain=abs(pred)<=radius
changed_sign=np.sign(pred)!=np.sign(measured)
summary=[]
for interval in ['lead','early']:
    for area in ['all','flip']:
        idx=np.array([r['window']==interval for r in labels])
        if area=='flip':idx &= changed_sign
        summary.append(dict(window=interval,scope=area,total=int(idx.sum()),ambiguous=int((idx&uncertain).sum()),
             clear=int((idx&~uncertain).sum()),errors_on_clear=int((idx&~uncertain&new_wrong).sum()),
             original_errors=int((idx&wrong).sum()),equal_errors=int((idx&new_wrong).sum())))
points=[dict(**details[i],lower=pred[i]-radius[i],upper=pred[i]+radius[i],ambiguous=int(uncertain[i]))
        for i in np.flatnonzero(changed_sign)]
save('reversals.csv',points);save('uncertainty.csv',summary)
print('Verified 1715 contact comparisons, eight gyro corners per sample and',len(points),'sign reversals')
