"""Independently sum native normal forces and separate contact detection from nonzero load."""
from pathlib import Path
import numpy as np,json,gzip,hashlib,csv,sys
from collections import defaultdict
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-native-head'
src=base/'records/evaluations'/out.name
spec=json.loads((base/'configs/experiments/rise_native_head.json').read_bytes())
def checked(rel):
    data=(base/rel).read_bytes()
    assert hashlib.sha256(data if rel.endswith('.npz') else data.replace(b'\r\n',b'\n')).hexdigest()==spec['source'][rel]
    return base/rel
with np.load(checked('records/reports/rise-pitch-only/pairs.npz')) as z:old=dict(z)
with checked('records/reports/rise-head-boundary/crossings.csv').open() as f:cross=list(csv.DictReader(f))
def save(name,rows):
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            wr.writeheader();wr.writerows(rows)
    with (out/name).open() as f:
        for a,b in zip(csv.DictReader(f),rows,strict=True):
            for k,v in b.items():
                if isinstance(v,float):assert abs(float(a[k])-v)<1e-6,(k,v,a[k])
                else:assert a[k]==str(v),(k,v,a[k])
names=['first','repeat','query1','query2'];fixed=spec['fixed']
dest=out/'native.json.gz'
if '--extract' in sys.argv:
    payload={k:json.loads((src/(k+'.json')).read_bytes()) for k in names}
    data=json.dumps(payload,separators=(',',':')).encode()
    dest.write_bytes(gzip.compress(data,mtime=0))
    recorded=[dict(np.load(src/(k+'.npz'))) for k in names[:2]]
    for r in recorded:assert r['worlds'].tolist()==fixed
    for key in ['q','v','u','act','constraint']:
        a,b=[r[key] for r in recorded]
        if key=='u':np.testing.assert_array_equal(a,b)
        if key in ('q','v','act'):np.testing.assert_array_equal(a[0],b[0])
    selected=[fixed.index(w) for w in old['worlds']]
    np.savez_compressed(out/'replayed.npz',**{key:np.stack([r[key][:,selected] for r in recorded]) for key in ['q','v','u','act','constraint']})
payload=json.loads(gzip.decompress(dest.read_bytes()))
with np.load(out/'replayed.npz') as z:d=dict(z)
for k in ['q','v','act']:np.testing.assert_array_equal(d[k][0,0],d[k][1,0])
for u in d['u']:np.testing.assert_array_equal(u,old['target'][0])
receipt=json.loads((out.parent/'rise-pitch-only/restore.json').read_bytes())['saved']
assert receipt['control']==342
records={};points=defaultdict(list);addresses=set()
for name in names:
    obj=payload[name]
    assert obj['proof']==receipt['proof'] and obj['dt']==.004
    assert obj['cone'] in [0,1] and obj['weight']>0
    for role,t,w,ch,geom,slot,x,y,z,gap,address,dim,parts in obj['hits']:
        assert (role,t,slot) not in addresses
        addresses.add((role,t,slot))
        n=(dim-1)*2 if dim>1 and not obj['cone'] else 1
        assert len(parts)==(n if address>=0 else 0)
        points[role,t,w,ch].append((gap,max(0.,sum(parts))/obj['weight'],x,y,z,address,geom))
    for role,t,w,count,*values in obj['frames']:
        assert (role,t,w) not in records
        rec=dict(role=role,solve=t,ms=4*t,world=w,rows=count)
        for ch,key in enumerate(['head','left','right'],1):
            pts=points[role,t,w,ch]
            assert abs(sum(x[1] for x in pts)-values[ch-1])<2e-6
            rec[key]=values[ch-1]
            if key!='head':continue
            best=min(pts) if pts else None
            rec.update(contacts=len(pts),active=sum(x[5]>=0 for x in pts),loaded=sum(x[1]>0 for x in pts),
                native_um=best[0]*1e6 if best else '',x=best[2] if best else '',y=best[3] if best else '',z=best[4] if best else '')
        records[role,t,w]=rec
assert len(records)==2260
paired=[]
for w in fixed:
    for t in range(130):
        a,b=[records[role,t,w] for role in names[:2]]
        if w in (297,439,677):
            paired.extend([a,b])
save('replay.csv',paired)
query=[]
for row in cross:
    t=int(row['solve']);w=int(row['world']);arm=old['roles'].tolist().index(row['role'])
    x,y=[records[f'{name}-{arm}',t,w] for name in names[2:]]
    past=float(row['head_bw'])
    query.append(dict(world=w,role=row['role'],ms=t*4,gap_um=float(row['gap_um']),saved=past,
        count1=x['contacts'],count2=y['contacts'],rows1=x['active'],rows2=y['active'],
        native1=x['native_um'],native2=y['native_um'],bw1=x['head'],bw2=y['head'],
        same_points=int(sorted(p[:1]+p[2:5] for p in points[x['role'],t,w,1])==sorted(p[:1]+p[2:5] for p in points[y['role'],t,w,1])),
        same_load_flag=int((x['head']>0)==(y['head']>0)==(past>0))))
save('query.csv',query)
print('Verified',len(records),'native samples,',len(addresses),'contacts,',len(query),'matched historical poses,',sum(r['same_points'] for r in query),'repeated contact sets,',sum(r['same_load_flag'] for r in query),'matching load flags')
