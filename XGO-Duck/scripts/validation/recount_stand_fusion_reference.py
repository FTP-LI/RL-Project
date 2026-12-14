"""Replay only the two hash-pinned vendor math files offline; verify fresh and repeated IMU timestamps."""
import ast,csv,hashlib,io,json,sys,tarfile,types,zipfile
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/stand-fusion-reference'
cfg=json.loads((base/'configs/experiments/stand_fusion_reference.json').read_bytes())
for name,h in cfg['files'].items():
    data=(base/name).read_bytes()
    if not name.endswith('.npz'):
        data=data.replace(b'\r\n',b'\n')
        if name.endswith('source-map.json'):data=data.replace(b'\n',b'\r\n')
    assert hashlib.sha256(data).hexdigest()==h,name
source=json.loads((out.parent/'board-support-audit/source-map.json').read_bytes())
def vendor():
    package=base/json.loads((base/'configs/experiments/board_support_audit.json').read_bytes())['package']
    with package.open('rb') as fh:assert hashlib.file_digest(fh,'sha256').hexdigest()==source['package']
    with zipfile.ZipFile(package) as z:
        member,=[p for p in z.namelist() if p.endswith('.ard')]
        with tarfile.open(fileobj=io.BytesIO(z.read(member))) as t:
            for module in ['rl_core','proc']:
                record=source['sources'][f'python/{module}.py']
                data=t.extractfile(record['source']).read()
                assert hashlib.sha256(data).hexdigest()==record['sha256']
                tree=ast.parse(data.decode('utf8'))
                imports={a.name for row in ast.walk(tree) if isinstance(row,ast.Import) for a in row.names}
                imports.update(row.module for row in ast.walk(tree) if isinstance(row,ast.ImportFrom))
                assert imports<={'__future__','math','numpy','time','dataclasses','typing','rl_core'},imports
                instance=types.ModuleType(module)
                sys.modules[module]=instance
                exec(compile(tree,record['source'],'exec'),vars(instance))
    assert instance.GRAVITY_TAU==cfg['tau'] and instance.GYRO_ALPHA==cfg['alpha']
    return instance.SignalFilter
def rows(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(path,items):
    p=out/path
    if '--write' in sys.argv:
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
            w.writeheader();w.writerows(items)
    for a,b in zip(rows(p),items,strict=True):
        for k,x in b.items():
            if isinstance(x,(float,np.floating)):assert abs(x-float(a[k]))<1e-6
            else:assert str(x)==a[k]
origin=out.parent/'stand-feedback-sensitivity'
ref=rows(origin/'windows.csv')
with np.load(origin/'local.npz') as z:m=z['transforms'][0]
with np.load(out.parent/'rise-turn-at-428/turn.npz') as z:
    q=z['q'].reshape(9,441,-1).astype(float)
    v=z['v'].reshape(9,441,-1).astype(float)
with np.load(out.parent/'rise-contact-refresh/mesh.npz') as z:mesh=z['vertices']
off=5*np.arange(1,88)
height=q[:,off,2].flatten()
truth=np.array([int(row['contact']) for row in ref],bool)
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def sample(ms):
    u,p=divmod(ms,4)
    a=q[:,u,3:7]
    b=q[:,u+1,3:7]
    b=np.where((a*b).sum(1,keepdims=True)<0,-b,b)
    w,x,y,z=unit(a+(b-a)*(p/4)).T
    vertical=np.column_stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)])
    rate=v[:,u,3:6]*(1-p/4)+v[:,u+1,3:6]*(p/4)
    return -vertical,rate
def distance(grav):
    a=np.einsum('ij,ijk->ik',-grav,m)
    return (height+a[:,0]+np.array([(mesh@n).min() for n in a[:,1:]]))*1e6
def gravity_track(step,duplicate=False):
    # All times are from this synthetic clock. Inputs to the filter use body axes and degrees per second.
    stamps=[];fresh=[];expected=[];measured=[]
    if live:streams=[factory() for _ in range(9)]
    for t in range(0,1741,step):
        age=t%20 if duplicate else 0
        imu=t-age
        direct,rate=sample(imu)
        if t==0:
            grav=direct.copy();gyro=rate.copy()
        elif not age:
            dt=(20 if duplicate else step)/1000
            prediction=unit(grav-np.cross(rate,grav)*dt)
            weight=np.exp(-dt/cfg['tau'])
            grav=unit(weight*prediction+(1-weight)*direct)
            ga=cfg['alpha']**(dt/.01)
            gyro=ga*gyro+(1-ga)*rate
        expected.append(np.column_stack((grav,gyro)))
        stamps.append([t,imu]);fresh.append(int(age==0))
        if live:
            frame=[]
            for j,f in enumerate(streams):
                obs=f.update(9.8*direct[j],np.degrees(rate[j]),[0.]*15,[0.]*15,timestamp=t/1000,imu_timestamp=imu/1000)
                assert obs['imu_fusion_ready'] and obs['imu_fusion_updated']==(not age)
                frame.append(obs['grav']+obs['gyro_rad'])
            measured.append(frame)
    tag='repeat' if duplicate else f'dt{step}'
    if live:actual[tag]=np.array(measured)
    np.testing.assert_allclose(actual[tag],expected,atol=1e-10,rtol=0)
    if duplicate:
        np.testing.assert_array_equal(actual[tag][1::2,:,:3],actual[tag][:-1:2,:,:3])
        # The reused path uses math.radians; the fresh path can differ by one rounding unit.
        np.testing.assert_allclose(actual[tag][1::2,:,3:],actual[tag][:-1:2,:,3:],atol=2e-15,rtol=0)
    timeline.extend(dict(case=tag,receive=t,imu=u,updated=k) for (t,u),k in zip(stamps,fresh))
    return actual[tag][20//step::20//step,:,:3].transpose(1,0,2).reshape(-1,3)
live='--vendor' in sys.argv
store=out/'filtered.npz'
if live:
    factory=vendor();actual={}
else:
    with np.load(store) as z:actual=dict(z)
timeline=[];records=[];summary=[]
ideal=np.stack([sample(t)[0] for t in range(20,1741,20)],axis=1).reshape(-1,3)
base_gap=distance(ideal)
variants={'direct':ideal,**{f'dt{x}':gravity_track(x) for x in cfg['dt']},'repeat':gravity_track(10,True)}
np.testing.assert_array_equal(variants['dt20'],variants['repeat'])
if live and '--write' in sys.argv:np.savez_compressed(store,**actual)
for name,axis in variants.items():
    err=np.degrees(np.arctan2(np.linalg.norm(np.cross(axis,ideal),axis=1),(axis*ideal).sum(1)))
    gap=distance(axis)
    for i,row in enumerate(ref):
        records.append(dict(case=name,**{k:row[k] for k in ['role','world','k','contact','through_entry','entry']},angle_deg=err[i],gap_um=gap[i]))
    for scope in ['all','through_entry','entry']:
        mask=np.array([True if scope=='all' else bool(int(row[scope])) for row in ref])
        summary.append(dict(case=name,scope=scope,n=int(mask.sum()),touch=int((truth&mask).sum()),
              missed=int((truth&mask&(gap>=0)).sum()),false_contact=int((~truth&mask&(gap<0)).sum()),
              changes=int((((gap<0)!=(base_gap<0))&mask).sum()),median_deg=float(np.median(err[mask])),p95_deg=float(np.percentile(err[mask],95))))
        if scope=='through_entry':print(name,*list(summary[-1].values())[4:])
save('summary.csv',summary);save('frames.csv',records);save('timestamps.csv',timeline)
print('Verified',sum(x.shape[0]*x.shape[1] for x in actual.values()),'filter outputs including 783 reused samples;',len(records),'geometry checks')
