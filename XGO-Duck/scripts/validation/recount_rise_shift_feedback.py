"""Verify restored state and fixed-scene, terminal standing metrics under live control."""
import csv,numpy as np,json,sys
from pathlib import Path
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-shift-feedback'
src=base/'records/evaluations'/out.name
spec=json.loads((base/'configs/experiments/rise_shift_feedback.json').read_bytes())
order=spec['order'];worlds=spec['fixed']
assert order==['original','xy','xy','original'] and spec['steps']==208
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
q=d['q'].astype(float);v=d['v'].astype(float)
assert q.shape==(4,208,8,21) and np.isfinite(q).all() and np.isfinite(v).all()
tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,:,:,4:6]**2).sum(-1),-1,1)))
speed=np.linalg.norm(v[:,:,:,3:6],axis=-1)
lo,hi=np.asarray(spec['limits']).T;tol=np.deg2rad(spec['tolerance_deg'])
within=((q[...,7:]>=lo-tol)&(q[...,7:]<=hi+tol)).all(-1)
tests=dict(tilt=tilt<=15,rate=speed<=1.,height=abs(q[:,:,:,2]-.139158)<=.02,
    feet=d['feet'].all(-1),active=d['active'],joint=within)
ok=np.logical_and.reduce(list(tests.values()))
keep=np.arange(343,551)>=401
assert keep.sum()==150
rows=[];pairs=[]
for j,w in enumerate(worlds):
    for i,loc in enumerate(order):
        hand=d['entry'][i,:,j]
        valid=hand[hand>=0]
        if len(valid):assert (valid==valid[0]).all() and valid[0]==342+np.flatnonzero(hand>=0)[0]
        hold=ok[i,keep,j]
        rows.append(dict(world=w,trial=i+1,location=loc,entry=int(valid[0]) if len(valid) else '',
             stable=int(hold.sum()),first=int(401+np.argmax(~hold)) if not hold.all() else '',complete=int(hold.all()),
             **{k:int((~t[i,keep,j]).sum()) for k,t in tests.items()}))
    for loc,i,n in [('original',0,3),('xy',1,2)]:
        def first(x):return 342+int(np.argmax(x)) if x.any() else ''
        head=d['head'][i,:,j]!=d['head'][n,:,j]
        target=abs(d['issued'][i,:,j]-d['issued'][n,:,j]).max(1)>2e-5
        load=abs(d['load'][i,:,j]-d['load'][n,:,j]).max(1)>.05
        flip=ok[i,keep,j]!=ok[n,keep,j]
        pairs.append(dict(world=w,location=loc,first_head=first(head),head=int(head.sum()),first_target=first(target),
             first_load=first(load),load=int(load.sum()),hold_difference=int(flip.sum())))
def save(file,items):
    if '--write' in sys.argv:
        with (out/file).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=items[0],lineterminator='\n')
            w.writeheader();w.writerows(items)
    with (out/file).open() as f:assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in items]
save('standing.csv',rows);save('pairs.csv',pairs)
for i,loc in enumerate(order):print(loc,i+1,'missing',[r['world'] for r in rows if r['trial']==i+1 and not r['complete']])
print('Verified',d['motor'].size,'initial targets and',ok[:,keep,:].size,'terminal standing frames')
