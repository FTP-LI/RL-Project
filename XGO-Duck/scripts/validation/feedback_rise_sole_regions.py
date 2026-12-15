"""Audit the pre-command gyro hypothesis against the earlier replay and the historical original signals."""
from regions_rise_sole_regions import *
old=past.parent/'rise-ankle-677-repeats'
rows=[];cases=[];history=[];summary=[]
def readobs(kind,t,z,meta):
    f=out/(kind+'-'+t+'-input.npz')
    n=0 if kind=='exact' else 2
    ix=meta['worlds'].index(677)
    if '--export' in sys.argv:
        values=[]
        for role in meta['order']:
            key=t+'-'+role
            a=root/'records/evaluations'/past.name/kind/(key+'.npz')
            assert sha(a)==meta['arms'][key]['sha256']
            with np.load(a) as p:
                assert p['k'][n]==365
                values.append(np.r_[p['obs'][n,ix],p['ages'][n,ix],p['q'][n,ix],p['v'][n,ix]])
        np.savez_compressed(f,pack=np.stack(values))
        hashes[f.name]=sha(f)
    assert sha(f)==hashes[f.name]
    with np.load(f) as src:values=src['pack']
    assert values.shape==(4,104)
    np.testing.assert_array_equal(values[:,-41:],z['sub'][:,5*n])
    np.testing.assert_array_equal(values[:,61:63],np.ones((4,2)))
    if kind=='exact':np.testing.assert_array_equal(values,np.repeat(values[:1],4,0))
    return values
if '--export' in sys.argv:
    hashes={};sys.argv.append('--write')
else:hashes=read(out/'observations.json')
match={}
for kind,offset in [('exact',0),('pulse',10)]:
    meta=read(past/(kind+'.json'))
    for t in sorted(meta['traces']):
        z=load(t,kind)
        inp=readobs(kind,t,z,meta)
        if kind=='exact':
            key=t[:-1]
            if key in match:np.testing.assert_array_equal(match[key],inp[0])
            else:match[key]=inp[0]
        for j,(a,b) in enumerate([(0,1),(3,2)],1):
            k=offset+4
            gap=distance(*[patch(z['contacts'][i,k]) for i in (a,b)])
            strengths=z['load_newton'][[a,b],offset:,2]
            ok=(strengths>0).all(1)
            pred=inp[a,0]>-.24
            rows.append(dict(kind=kind,tag=t,pair=j,base_x=inp[a,0],change_x=inp[b,0],lag=int(inp[a,61]),
                predicted=int(pred),same_side=int(pred==(inp[b,0]>-.24)),gap56_mm=gap,switch=int(gap>20),
                baseline=int(ok[0]),modified=int(ok[1]),gain=int(not ok[0] and ok[1]),loss=int(ok[0] and not ok[1])))
    for bound in (10,20,30):
        sub=[x for x in rows if x['kind']==kind]
        for pred in (0,1):
            u=[x for x in sub if x['predicted']==pred]
            summary.append(dict(kind=kind,threshold=bound,predicted=pred,n=len(u),
                switched=sum(x['gap56_mm']>bound for x in u),matched=sum((x['gap56_mm']>bound)==pred for x in u),
                gains=sum(x['gain'] for x in u),losses=sum(x['loss'] for x in u)))
    for x in sub:
        t=x['tag'];z=load(t,kind)
        for i in ([0,1] if x['pair']==1 else [3,2]):
            j=offset+4
            a=z['sub'][i,j].astype(float)
            p=corners(a[None,:21],a[None,21:])[2]
            c=z['contacts'][i,j].astype(float)
            region_id=contacts(a[None,:21],c[None])[0]
            N=c[(region_id==1)&(c[:,0]==2),6].sum()
            cases.append(dict(kind=kind,tag=t,pair=x['pair'],role=meta['order'][i],height_um=p[0,1,2]*1e6,outer_N=N))
if '--export' in sys.argv:(out/'observations.json').write_bytes((json.dumps(hashes,indent=2)+'\n').encode())
assert len(match)==4 and len(rows)==32
meta=read(old/'receipt.json')
for t,h in meta['traces'].items():
    f=old/(t+'.npz');assert sha(f)==h
    with np.load(f) as z:
        for i in (0,3):
            assert z['ticks'][i,14]==365
            x=z['obs'][i,365-347,0];a=z['sub'][i,14].astype(float)
            p=corners(a[None,:21],a[None,21:])[2]
            c=z['contacts'][i,14].astype(float)
            hit=(contacts(a[None,:21],c[None])[0]==1)&(c[:,0]==2)
            history.append(dict(tag=t,role=meta['order'][i],gyro_x=x,lag=z['ages'][i,18,0],
                above_split=int(x>-.24),outer_um=p[0,1,2]*1e6,outer_N=c[hit,6].sum(),left_N60=z['load_newton'][i,15,2]))
for name,data in [('predictions',rows),('feedback',summary),('observed',cases),('history',history)]:emit(name+'.csv',data)
print('Verified 64 pre-command packets, 32 paired forecasts and 8 historical originals')
