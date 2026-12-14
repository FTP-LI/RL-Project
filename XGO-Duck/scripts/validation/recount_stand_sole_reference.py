"""Height-free comparison on fixed pre-handoff samples. No simulation steps."""
from pathlib import Path
import csv,hashlib,io,json,sys
import numpy as np

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/stand-sole-reference'
plan=json.loads((base/'configs/experiments/stand_sole_reference.json').read_bytes())
for path,h in plan['sources'].items():
    data=(base/path).read_bytes()
    if not path.endswith('.npz'):data=data.replace(b'\r\n',b'\n')
    assert hashlib.sha256(data).hexdigest()==h
source=out.parent/'stand-fusion-reference'
with (source/'frames.csv').open() as fp:frames=list(csv.DictReader(fp))
ref=[r for r in frames if r['case']=='direct']
index=np.array([i for i,r in enumerate(ref) if int(r['through_entry'])])
rows=[ref[x] for x in index]
truth=np.array([int(r['contact']) for r in rows],bool)
entry=np.array([int(r['entry']) for r in rows],bool)
assert len(index)==62 and truth.sum()==39 and entry.sum()==9 and not (truth&entry).any()
with np.load(out.parent/'rise-turn-at-428/turn.npz') as z:
    raw=z['q'].reshape(9,441,21)[:,5:440:5].reshape(-1,21)[index].astype(float)
w,x,y,z=(raw[:,3:7]/np.linalg.norm(raw[:,3:7],axis=1,keepdims=True)).T
up=np.stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],axis=-1)
axes={'ideal':up,'direct':up}
with np.load(source/'filtered.npz') as f:
    for mode,dt in [('dt4',4),('dt10',10),('dt20',20),('repeat',10)]:
        axes[mode]=-f[mode][20//dt::20//dt,:,:3].transpose(1,0,2).reshape(-1,3)[index]
np.testing.assert_array_equal(axes['dt20'],axes['repeat'])
angle=2*np.pi/json.loads((base/'configs/experiments/stand_servo_resolution.json').read_bytes())['M_N']
joints=np.stack([raw[:,7:],np.rint(raw[:,7:]/angle)*angle])
package=out/'geometry.npz'
if '--geometry' in sys.argv:
    import mujoco as mj
    model=base/'records/evaluations/rise-head-free-streak/selected-first/pivot-journal/native-planner.mjb'
    assert hashlib.sha256(model.read_bytes()).hexdigest()==plan['model_sha256']
    m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m)
    records={}
    for body in ('head','left_foot','right_foot'):
        g=m.geom('robot/'+body+'_collision').id
        mesh=m.geom_dataid[g];start=m.mesh_vertadr[mesh];count=m.mesh_vertnum[mesh]
        assert mesh>=0 and count>0
        records[body+'_vertices']=m.mesh_vert[start:start+count].copy()
        matrices=[]
        for v in joints.reshape(-1,14):
            d.qpos[:]=np.r_[0,0,0,1,0,0,0,v]
            mj.mj_fwdPosition(m,d)
            matrices.append(np.column_stack([d.geom_xpos[g],d.geom_xmat[g].reshape(3,3)]))
        records[body]=np.array(matrices).reshape(2,len(index),3,4)
    np.savez_compressed(package,**records,joints=joints)
with np.load(package) as f:local=dict(f)
np.testing.assert_array_equal(local['joints'],joints)

def minimum(body,axis,variant):
    # The trunk is fixed at the origin. No world height enters either estimate.
    proj=np.einsum('ij,ijk->ik',axis,local[body][variant])
    vertices=local[body+'_vertices']
    return 1e3*(proj[:,0]+np.array([(vertices@u).min() for u in proj[:,1:]]))

def emit(file,data):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=data[0],lineterminator=chr(10))
    writer.writeheader()
    for r in data:
        writer.writerow({k:f'{v:.7f}' if isinstance(v,float) else v for k,v in r.items()})
    path=out/file
    if '--write' in sys.argv:path.write_text(buf.getvalue(),encoding='utf8',newline='')
    assert path.read_text(encoding='utf8')==buf.getvalue()

stats=[];paths=[];timeline=[]
for mode,axis in axes.items():
    head,left,right=[minimum(b,axis,int(mode!='ideal')) for b in ('head','left_foot','right_foot')]
    check=head+raw[:,2]*1000
    if mode=='ideal':np.testing.assert_array_equal(check<0,truth)
    else:
        known=[r for r in frames if r['case']==mode]
        for i,r in zip(index,rows):
            assert all(known[i][k]==r[k] for k in ('role','world','k','contact','entry'))
        np.testing.assert_allclose(1000*check,[float(known[i]['gap_um']) for i in index],atol=1e-6,rtol=0)
    for name,sole in [('low',np.minimum(left,right)),('high',np.maximum(left,right))]:
        gap=head-sole
        clear=gap>0
        miss=truth&clear
        false=(~truth)&(~clear)
        # A perfect threshold must be >= every contact and < every free value.
        def ceiling(mask):
            a=gap[mask&truth];b=gap[mask&~truth]
            if not len(a) or not len(b):return dict(max_touch=None,min_free=None,separable=None)
            return dict(max_touch=a.max(),min_free=b.min(),separable=int(a.max()<b.min()))
        for i,r in enumerate(rows):
            timeline.append(dict(mode=mode,reference=name,role=r['role'],world=r['world'],k=r['k'],entry=r['entry'],
                contact=int(truth[i]),head_mm=head[i],left_mm=left[i],right_mm=right[i],gap_mm=gap[i],clear=int(clear[i])))
        batch=[]
        for run in np.unique(index//87):
            mask=(index//87)==run
            assert (entry&mask).sum()==1
            def first(flag):
                hits=np.flatnonzero(flag&mask)
                return int(rows[hits[0]]['k']) if len(hits) else None
            r=rows[np.flatnonzero(mask)[0]]
            rec=dict(mode=mode,reference=name,role=r['role'],world=r['world'],n=int(mask.sum()),
               entry=first(entry),miss=int((miss&mask).sum()),false=int((false&mask).sum()),
               first_error=first(miss|false),first_miss=first(miss),entry_false=int((entry&mask&false).sum()),**ceiling(mask))
            batch.append(rec);paths.append(rec)
        stats.append(dict(mode=mode,reference=name,missed=int(miss.sum()),false=int(false.sum()),
              entry_false=int((entry&false).sum()),with_miss=sum(int(r['miss']>0) for r in batch),
              mixed=sum(r['separable'] is not None for r in batch),separable_paths=sum(r['separable']==1 for r in batch),
              **ceiling(np.ones(len(gap),bool))))
emit('summary.csv',stats);emit('paths.csv',paths);emit('frames.csv',timeline)
print('Verified',len(timeline),'gap estimates on 62 fixed samples and',len(paths),'path checks')

# Keep every role of a held-out world together. Thresholds are not adopted.
splits=[];overall=[]
world=np.array([int(r['world']) for r in rows])
for mode in axes:
    for reference in ('low','high'):
        subset=[r for r in timeline if r['mode']==mode and r['reference']==reference]
        x=np.array([r['gap_mm'] for r in subset])
        flagged=np.zeros(len(rows),bool)
        for w in sorted(set(world)):
            test=world==w
            threshold=x[~test&truth].max()
            clear=(x>threshold)&test
            flagged|=clear
            assert (entry&test).sum()==3
            splits.append(dict(mode=mode,reference=reference,held_out=w,threshold_mm=threshold,
               touches=int((truth&test).sum()),false_clear=int((truth&clear).sum()),
               free=int((test&~truth).sum()),recognized=int((~truth&clear).sum()),entries=int((entry&clear).sum())))
        overall.append(dict(mode=mode,reference=reference,false_clear=int((flagged&truth).sum()),
               recognized=int((flagged&~truth).sum()),entries=int((flagged&entry).sum()),unknown=int((~flagged).sum())))
emit('transfer.csv',splits);emit('pooled.csv',overall)
print('Verified 744 height-free estimates, 108 path checks and 36 leave-one-world-out comparisons')
