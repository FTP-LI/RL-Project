"""Verify restored state and ground reaction wrenches at native 4 ms resolution."""
import csv,numpy as np,json,sys
from pathlib import Path
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-ground-torque'
src=base/'records/evaluations'/out.name
spec=json.loads((base/'configs/experiments/rise_ground_torque.json').read_bytes())
order=spec['order'];worlds=spec['fixed']
assert order==['original','xy','xy','original'] and spec['steps']==88
proof=json.loads((out.parent/'rise-pitch-only/restore.json').read_bytes())['saved']
dest=out/'measurements.npz'
if '--extract' in sys.argv:
    results=[];notes=[]
    for trial,location in enumerate(order):
        tag=f'{trial:02d}-{location}'
        with np.load(src/(tag+'.npz')) as f:z=dict(f)
        with np.load(src/(tag+'-first.npz')) as f:z.update(dict(f))
        results.append(z)
        notes.append(json.loads((src/(tag+'.json')).read_bytes()))
    (out/'restores.json').write_text(json.dumps(notes,indent=2)+'\n')
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in results]) for k in results[0]})
with np.load(dest) as f:d=dict(f)
notes=json.loads((out/'restores.json').read_bytes())
assert len(notes)==4 and all(n['restored']==proof['proof'] and n['planner']==proof['memory'] for n in notes)
assert d['motor'].shape==(4,896,14)
np.testing.assert_allclose(d['motor'],d['reference'],atol=2e-5,rtol=0)
for i,loc in enumerate(order):
    np.testing.assert_array_equal(d['worlds'][i],worlds)
    expected=d['initial'][0].astype(float)
    if loc=='xy':expected[:,:2]-=np.rint(expected[:,:2])
    np.testing.assert_array_equal(d['initial'][i],expected)
    np.testing.assert_array_equal(d['issued'][i,0],d['motor'][i,worlds])
    np.testing.assert_array_equal(d['prev'][i,1:],d['issued'][i,:-1])
    np.testing.assert_array_equal(d['sensed'][0,0],d['sensed'][i,0])
from hashlib import sha256
refpath=out.parent/'rise-shift-feedback/measurements.npz'
assert sha256(refpath.read_bytes()).hexdigest()==spec['source'][refpath.relative_to(base).as_posix()]
with np.load(refpath) as z:old=dict(z)
same=np.testing.assert_array_equal
same(d['initial'],old['initial'])
same(d['motor'],old['motor'])
assert d['active'].all() and d['q'].shape==(4,88,8,21)
assert spec['first_capture']==380 and spec['end_capture']==424 and spec['dt']==.004
watch=spec['watch'];assert watch==[223,297,439,677]

def save(name,rows):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader();w.writerows(rows)
    with (out/name).open() as f:
        for a,b in zip(csv.DictReader(f),rows,strict=True):
            assert a.keys()==b.keys()
            for k,v in b.items():
                if isinstance(v,float):assert abs(float(a[k])-v)<1e-8
                else:assert a[k]==str(v)

from wrench_rise_ground_torque import solve_wrench,rates
def first(mask,start):
    i=np.flatnonzero(mask)
    return start+int(i[0]) if len(i) else ''
summary=[];signals=[];windows=[];checks=[];directions=[]
def audit(file):
    q=file['q'];v=file['v']
    same(file['worlds'],watch)
    for item in file.values():assert np.isfinite(item).all()
    assert q.shape==(220,4,21)
    same(q[1:],file['after'][:-1]);same(v[1:],file['after_v'][:-1])
    columns=[worlds.index(w) for w in watch]
    for a,b in [('q','after'),('v','after_v')]:
        same(file[a][::5],d[a][i,37:81][:,columns])
        same(file[b][4::5],d[a][i,38:82][:,columns])
    sums,t,j,kind,side,along,torque,M=solve_wrench(file,watch,i,checks)
    sel=(j==watch.index(439))&(kind==3)&(t>=55)&(t<105)
    directions.append(dict(trial=i+1,location=order[i],world=439,
      lateral_Nms=float(.004*side[sel].sum()),forward_Nms=float(.004*along[sel].sum()),
      direct_Nms=float(.004*torque[sel,2].sum()),right_Nms=float(.004*M[sel,2].sum()),
      roll_change=float(d['issued'][i,49,worlds.index(439),10]-d['prev'][i,49,worlds.index(439),10])))
    return sums
for i,loc in enumerate(order):
    tag=f'{i:02d}-{loc}-ground.npz'
    if '--extract' in sys.argv:
        (out/tag).write_bytes((src/tag).read_bytes())
    with np.load(out/tag) as z:raw=dict(z)
    values=audit(raw)
    for j,w in enumerate(watch):
        col=worlds.index(w)
        ident=dict(world=w,trial=i+1,location=loc)
        stats={}
        for name,z in [('old',old),('now',d)]:
            y,m=rates(z['q'][i,:81,col],z['v'][i,:81,col])
            stats.update({name+'_401':float(m[58]),name+'_vertical_401':float(y[58]),
                name+'_first':first(m[58:]>1,401),name+'_count':int(sum(m[58:]>1)),
                name+'_vertical_first':first(abs(y[58:])>1,401)})
        dv=abs(old['v'][i,:81,col]-d['v'][i,:81,col]).max(axis=-1)
        summary.append(dict(**ident,**stats,first_velocity_gap=first(dv>1.e-4,343),
            same_first=int(stats['old_first']==stats['now_first']),same_401_gate=int((stats['old_401']<=1)==(stats['now_401']<=1))))
        y,m=rates(raw['q'][:,j],raw['v'][:,j])
        y1,m1=rates(raw['after'][:,j],raw['after_v'][:,j])
        force=values[:,j];weight=float(raw['weight'])
        for ix,state in enumerate(force):
            fields={}
            for n,label in enumerate(['other','head','left','right']):
                fields[label+'_Nm']=float(state[n,5])
                if n>=2:fields.update({label+'_fx':float(state[n,0]),label+'_fy':float(state[n,1]),label+'_bw':float(state[n,2]/weight)})
            signals.append(dict(**ident,k=380+ix//5,ms=(ix%5)*4,vertical=float(y[ix]),total=float(m[ix]),
                vertical_after=float(y1[ix]),total_after=float(m1[ix]),direct_Nm=float(state[:,6].sum()),
                net_Nm=float(state[:,5].sum()),**fields))
        if str(w) in spec['windows']:
            lo,hi=spec['windows'][str(w)]
            start=(lo-380)*5;end=(hi-380)*5;block=force[start:end]
            impulse=.004*block[:,:,5].sum(axis=0)
            windows.append(dict(**ident,start=lo,end=hi,initial=float(y[start]),final=float(y1[end-1]),
              other_Nms=float(impulse[0]),head_Nms=float(impulse[1]),left_Nms=float(impulse[2]),right_Nms=float(impulse[3]),
              net_Nms=float(impulse.sum()),direct_Nms=float(.004*block[:,:,6].sum()),double_count=int((block[:,2:,2]>=.1*weight).all(-1).sum()),
              solves=end-start))
save('check.csv',checks)
save('replay.csv',summary)
save('signals.csv',signals)
save('windows.csv',windows)
save('directions.csv',directions)
print('Checked 4 forks, 50176 initial targets,',len(signals),'solver steps and',sum(x['points'] for x in checks),'floor contacts')
