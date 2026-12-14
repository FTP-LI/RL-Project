"""Recount fixed-action repeatability and axis-specific contact changes."""
from pathlib import Path
from collections import defaultdict
import csv,sys,numpy as np,hashlib,json,gzip
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-plane-shift'
src=base/'records/evaluations'/out.name
spec=json.loads((base/'configs/experiments/rise_plane_shift.json').read_bytes())
def checked(rel):
    raw=(base/rel).read_bytes()
    assert hashlib.sha256(raw if rel.endswith(('npz','gz')) else raw.replace(b'\r\n',b'\n')).hexdigest()==spec['source'][rel]
    return base/rel
def read(f):
    with f.open() as h:return list(csv.DictReader(h))
def table(name,items):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=items[0],lineterminator='\n')
            wr.writeheader();wr.writerows(items)
    for a,b in zip(read(out/name),items,strict=True):
        for k,v in b.items():
            if isinstance(v,float):assert abs(float(a[k])-v)<1.e-6,(k,v,a[k])
            else:assert str(v)==a[k]
ref=read(checked('records/reports/rise-native-head/query.csv'))
prev=json.loads(gzip.decompress(checked('records/reports/rise-native-head/native.json.gz').read_bytes()))
with np.load(checked('records/reports/rise-pitch-only/pairs.npz')) as z:old=dict(z)
variants=spec['variants']
fixed=spec['fixed']
dest=out/'native.json.gz'
if '--extract' in sys.argv:
    files=['first','repeat','offsets']+[v+'-query'+str(k) for v in variants for k in [1,2]]
    obj={tag:json.loads((src/(tag+'.json')).read_bytes()) for tag in files}
    dest.write_bytes(gzip.compress(json.dumps(obj,separators=(',',':')).encode(),mtime=0))
    for tag in ['first','repeat']:
        with np.load(src/(tag+'.npz')) as f:p=dict(f)
        with np.load(src.parent/'rise-native-head'/(tag+'.npz')) as f:
            np.testing.assert_array_equal(f['worlds'],p['worlds'])
            np.testing.assert_array_equal(f['u'],p['u'])
            np.testing.assert_array_equal(f['v'][0],p['v'][0])
            np.testing.assert_array_equal(f['q'][0,:,2:],p['q'][0,:,2:])
            np.testing.assert_array_equal(f['q'][0,:,:2],p['q'][0,:,:2]+np.array(obj['offsets']['origin']))
    with np.load(src/'first.npz') as a,np.load(src/'repeat.npz') as b:
        np.testing.assert_array_equal(a['u'],b['u'])
        np.testing.assert_array_equal(a['v'][0],b['v'][0])
        np.testing.assert_array_equal(a['q'][0],b['q'][0])
        np.savez_compressed(out/'replay.npz',worlds=fixed,q=np.stack([a['q'],b['q']]),v=np.stack([a['v'],b['v']]),u=a['u'])
obj=json.loads(gzip.decompress(dest.read_bytes()))
offsets=obj.pop('offsets')
assert offsets['worlds']==fixed
shift=np.array(offsets['origin'])
with np.load(out/'replay.npz') as z:
    ids=[fixed.index(w) for w in old['worlds']]
    np.testing.assert_array_equal(z['q'][0,0],z['q'][1,0])
    np.testing.assert_array_equal(z['v'][0,0],z['v'][1,0])
    np.testing.assert_array_equal(z['q'][0,0,ids,:2]+shift[ids],old['pre_qpos'][0,0,:,:2])
    np.testing.assert_array_equal(z['u'][:,ids],old['target'][0])
    np.testing.assert_array_equal(z['u'],np.repeat(z['u'][::5],5,axis=0))
def verify(data):
    result={};points=defaultdict(list)
    for name,raw in data.items():
        assert raw['proof']==prev['first']['proof'] and raw['cone']==0
        for role,t,w,ch,geom,slot,x,y,z,dist,address,dim,forces in raw['hits']:
            assert len(forces)==(0 if address<0 else max(1,2*(dim-1)))
            points[name,role,t,w,ch].append((dist,geom,x,y,z,max(0.,sum(forces))/raw['weight']))
        for role,t,w,nefc,*loads in raw['frames']:
            for i,value in enumerate(loads,1):
                pts=points[name,role,t,w,i]
                assert abs(sum(x[-1] for x in pts)-value)<2.e-6
            head=points[name,role,t,w,1]
            result[name,role,t,w]=(sorted(r[:-1] for r in head),loads)
    return result
p=verify(prev);q=verify(obj)
assert len(q)==2800
rows=[]
for r in ref:
    t=int(r['ms'])//4;w=int(r['world']);arm=old['roles'].tolist().index(r['role'])
    rec=dict(world=w,role=r['role'],ms=int(r['ms']),mesh=float(r['gap_um']),saved=float(r['saved']))
    for v in variants:
        (pts,l),(again,m)=[q[v+'-query'+str(n),'query'+str(n)+'-'+str(arm),t,w] for n in [1,2]]
        rec[v+'_count']=len(pts);rec[v+'_um']=pts[0][0]*1e6 if pts else ''
        rec[v+'_load']=l[0];rec[v+'_same']=int(pts==again and (l[0]>0)==(m[0]>0))
        if v=='original':rec['matches_reference']=int(pts==p['query1','query1-'+str(arm),t,w][0])
    rows.append(rec)
table('positions.csv',rows)
outcomes=[]
for label,data in [('original',p),('xy',q)]:
    for w in fixed:
        a,b=[np.array([data[name,name,t,w][1] for t in range(130)]) for name in ['first','repeat']]
        flip=np.flatnonzero((a[:,0]>0)!=(b[:,0]>0))
        diff=abs(a-b);hit=np.flatnonzero(diff.max(1)>.05)
        outcomes.append(dict(location=label,world=w,head_flip=len(flip),first_head=int(4*flip[0]) if len(flip) else '',
          over=len(hit),first_load=int(4*hit[0]) if len(hit) else '',max_gap=float(np.max(diff))))
table('repeatability.csv',outcomes)
print('Verified',len(q),'new records,',len(rows),'historical positions,',len(outcomes),'repeat comparisons')
