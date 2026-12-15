"""Reconcile geometric points with the original loaded subset and repeat the translation test."""
from core_rise_replay_momentum import *
from audit_rise_replay_momentum import order
import gzip
source=out
out=source.parent/'rise-contact-translation'
cfg=read(root/'configs/experiments/rise_contact_translation.json')
payload=out/'native.json.gz'
if '--export' in sys.argv:
    payload.write_bytes((out.parents[1]/'evaluations'/out.name/payload.name).read_bytes())
    (out/'native.sha256').write_bytes((sha(payload)+'\n').encode())
assert sha(payload)==(out/'native.sha256').read_text().strip()
raw=json.loads(gzip.decompress(payload.read_bytes()))
assert raw['source']==cfg['traces'] and raw['steps']==0 and raw['clock']==[175,875]
z={w:load(source/('motor-'+w+'.npz'),cfg['traces'][w]) for w in cfg['tags']}
def hd(a,b):
    if not len(a)+len(b):return 0.
    if not len(a)*len(b):return ''
    d=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)*1000
    return max(d.min(0).max(),d.min(1).max())
def point(p):
    return np.array([x[1:3] for x in p],float).reshape(-1,2)
def publish(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader()
    for row in rows:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_bytes(buf.getvalue().encode())
    assert f.read_text(encoding='utf8')==buf.getvalue(),name
batches=[]
assert len(raw['queries'])==4
for rep,q in enumerate(raw['queries']):
    shift=cfg['shifts'][rep];assert q['shift']==shift and len(q['frames'])==528
    offsets={};cache={}
    for w,j,t,size,x,y in q['frames']:
        w=str(w);d=np.array([x,y]);a=z[w]['state'][j]
        assert 0<=j<16 and t in cfg['steps']
        np.testing.assert_array_equal(a[0,:2].round()*shift,d)
        np.testing.assert_array_equal((a[t,:2]-d.astype('f'))+d,a[t,:2])
        offsets[w,j,t]=d
        for region in (1,2,3):cache[w,j,t,region]=[]
    assert len(offsets)==528
    for w,j,t,region,g,x,y,h,dist,ad,dim in q['hits']:
        w=str(w);u,v=offsets[w,j,t]
        cache[w,j,t,region].append((g,x+u,y+v,h,dist,dim))
    for c in cache.values():c.sort()
    batches.append(cache)
assert batches[0]==batches[3] and batches[1]==batches[2]
orig,shift=batches[:2];records=[];pairs=[]
for key,v in orig.items():
    w,j,t,r=key;a=point(v);b=point(shift[key])
    loaded=z[w]['contacts'][j,t];active=loaded[(loaded[:,0]==r)&(loaded[:,6]>0),1:3].astype(float)
    # Match independent of row ordering; a loaded position may not be used twice.
    np.testing.assert_array_equal(a[np.lexsort(a.T)],active[np.lexsort(active.T)])
    miss=0 if not len(active) else float(np.linalg.norm(active[:,None,:]-a[None,:,:],axis=2).min(1).max()*1000) if len(a) else ''
    name=['','head','left','right'][r]
    records.append(dict(tag=w,arm=order(w)[j],ms=t*4,region=name,loaded=len(active),native=len(a),shifted=len(b),loaded_to_native_mm=miss,translation_mm=hd(a,b)))
    if j%4>1:continue
    k=j//4*4+3-j%4
    result=dict(tag=w,one=order(w)[j],two=order(w)[k],ms=t*4,region=name)
    for mode,tab in [('orig',orig),('shift',shift)]:
        u=point(tab[key]);v=point(tab[w,k,t,r]);gap=hd(u,v)
        result.update({mode+'_one':len(u),mode+'_two':len(v),mode+'_mm':gap,mode+'_flag':int(len(u)!=len(v) or gap!='' and gap>1.)})
    state=z[w]['state'];delta=state[k,t].astype(float)-state[j,t].astype(float)
    obs=z[w]['obs'];tick=t//5;do=obs[k,tick].astype(float)-obs[j,tick].astype(float)
    result.update(body_z_um=abs(delta[2])*1e6,quat_gap=np.linalg.norm(delta[3:7]),joint_max_urad=abs(delta[7:21]).max()*1e6,
        rate_gap=np.linalg.norm(delta[24:27]),obs_step=int(z[w]['ticks'][j,t]),
        sensor_equal_34=int(np.array_equal(obs[k,tick,:34],obs[j,tick,:34])),observed_gyro_gap=np.linalg.norm(do[:3]),observed_gravity_gap=np.linalg.norm(do[3:6]),
        observed_joint_max_urad=abs(do[6:20]).max()*1e6,observed_speed_gap=abs(do[20:34]).max())
    pairs.append(result)
publish('frames',records);publish('pairs',pairs)
print('Verified 2112 queries,',len(records),'frame regions and',len(pairs),'pair regions')
