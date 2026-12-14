"""Recount all fixed trials in the order specified before sampling."""
from pathlib import Path
from itertools import combinations
import csv,json,numpy as np,sys
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-shift-repeat'
src=base/'records/evaluations'/out.name
cfg=json.loads((base/'configs/experiments/rise_shift_repeat.json').read_bytes())
order=sum(cfg['order'],[])
assert order==['original','xy','xy','original','xy','original','original','xy']*2
fixed=cfg['fixed']
file=out/'trials.npz'
if '--extract' in sys.argv:
    trials=[]
    for i,name in enumerate(order):
        with np.load(src/f'{i:02d}-{name}.npz') as z:
            np.testing.assert_array_equal(z['worlds'],fixed)
            trials.append(dict(z))
    stamp=json.loads((src/'restores.json').read_bytes())
    assert len(stamp)==16 and all(s==stamp[0] for s in stamp)
    np.savez_compressed(file,**{k:np.stack([trial[k] for trial in trials]) for k in trials[0]})
    (out/'restores.json').write_text(json.dumps(stamp,indent=2)+'\n')
stamp=json.loads((out/'restores.json').read_bytes())
assert len(stamp)==16 and all(s==json.loads((out.parent/'rise-pitch-only/restore.json').read_bytes())['saved']['proof'] for s in stamp)
with np.load(file) as z:p=dict(z)
assert len(set(p['target_sha256']))==1
for i,name in enumerate(order):
    for k in ['v','ctrl','warm','worlds']:np.testing.assert_array_equal(p[k][0],p[k][i])
    a=p['q'][0].astype(float)
    if name=='xy':a[:,:2]-=np.rint(a[:,:2])
    np.testing.assert_array_equal(a,p['q'][i])
loads=p['loads']
assert loads.shape==(16,130,8,3) and np.isfinite(loads).all() and loads.min()>=0
def save(file,rows):
    if '--write' in sys.argv:
        with (out/file).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader();w.writerows(rows)
    with (out/file).open() as f:
        for a,b in zip(csv.DictReader(f),rows,strict=True):
            for k,v in b.items():assert str(v)==a[k]
def events(a,b):
    delta=abs(loads[a].astype(float)-loads[b])
    flip=(loads[a,:,:,0]>0)!=(loads[b,:,:,0]>0)
    return flip,delta.max(-1)>.05
pairs=[];detail=[];blocks=[]
for place in ['original','xy']:
    ids=[i for i,v in enumerate(order) if v==place]
    for a,b in combinations(ids,2):
        flip,over=events(a,b)
        block=a//4+1 if a//4==b//4 else 0
        row=dict(location=place,block=block,a=a+1,b=b+1,head=int(flip.sum()),load=int(over.sum()))
        pairs.append(row)
        if not block:continue
        blocks.append(row)
        for j,w in enumerate(fixed):
            detail.append(dict(location=place,block=block,world=w,head=int(flip[:,j].sum()),load=int(over[:,j].sum()),
                  first_ms=int(4*np.argmax(over[:,j])) if over[:,j].any() else ''))
assert len(detail)==64 and len(pairs)==56 and len(blocks)==8
save('pairs.csv',pairs);save('blocks.csv',blocks);save('worlds.csv',detail)
for place in ['original','xy']:
    for metric in ['head','load']:
        all_pairs=[r[metric] for r in pairs if r['location']==place]
        values=[r[metric] for r in blocks if r['location']==place]
        print(place,metric,values,sum(values),'range all pairs',min(all_pairs),max(all_pairs))
print('Verified 16 restores, 2080 solves, 16640 measured states and 56 pairings')
