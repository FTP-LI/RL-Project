"""Cross-check both directed orders and compute how input pose terms affect foot height."""
from sole_rise_fixed_sole_677 import out,past,base,read,sha,emit,sole,np,sys
import gzip,json,math
cfg=read(base/'records/experiments'/out.name/'query.json')
# The full local simulator plan records host-specific paths. Offline recounts use the archived
# solve inputs and query outputs instead. Both experiment manifests must pin the same plan.
pin=read(base/'configs/experiments/rise_fixed_sole_677.json')
assert cfg['source_plan']==pin['source_plan']=='configs/experiments/rise_wait_floor.json'
for key,h in cfg['sources'].items():
    if key==cfg['source_plan']:
        assert pin['sources'][key]==h
        if not (base/key).exists() and '--export' not in sys.argv:continue
    data=(base/key).read_bytes()
    if (base/key).suffix in ('.py','.sh','.md','.json'):data=data.replace(b'\r\n',b'\n')
    import hashlib
    assert hashlib.sha256(data).hexdigest()==h,key
f=out/'geometry.json.gz'
if '--export' in sys.argv:
    f.write_bytes((base/'records/evaluations'/out.name/f.name).read_bytes())
    sys.argv.append('--write')
assert sha(f)=='36665401c8582d6adc0a546d369f401e284344225297778a6f55a4f3c4933019'
z=json.loads(gzip.decompress(f.read_bytes()))
assert z['clock']==[175,875] and z['steps']==0 and len(z['queries'])==1240
assert z['groups']==[[0,2],[2,3],[3,7],[7,9],[9,10],[10,11],[11,12],[12,21]]
labels=['xy','height','orientation','hip_yaw_roll','pitch','knee','ankle','others']
singles=sorted({0,255,*[1<<j for j in range(8)],*[255^(1<<j) for j in range(8)]})
results={};order=[[],[]]
for rep,tag,w,t,mask,x,y,hits in z['queries']:
    assert w==677 and t in (14,15)
    key=(tag,t,mask)
    order[rep].append(key)
    item=(x,y,hits)
    if rep:assert results[key]==item,key
    else:
        assert key not in results
        results[key]=item
assert order[0]==order[1][::-1]
effects=[];endpoints=[];grid=[]
for tag in ['run2','run1','run3','run4']:
    with np.load(past/(tag+'.npz')) as p:states=p['sub'];contacts=p['contacts']
    for t in (14,15):
        a,b=states[[0,3],t,:21]
        masks=range(256) if tag=='run2' else singles
        q=np.repeat(a[None],len(masks),axis=0).astype(float)
        counts={}
        for j,mask in enumerate(masks):
            for i,(l,r) in enumerate(z['groups']):
                if mask&(1<<i):q[j,l:r]=b[l:r]
            x,y,hits=results[tag,t,mask]
            np.testing.assert_array_equal(q[j,:2],[x,y])
            counts[mask]=len(hits)
        low=sole(q,np.zeros((len(q),20)))[0].min(1)*1e6
        height=dict(zip(masks,low))
        for j,mask in enumerate(masks):
            grid.append(dict(tag=tag,ms=t*4,mask=mask,height_um=low[j],contacts=counts[mask]))
        for mask,k in [(0,0),(255,3)]:
            np.testing.assert_array_equal(q[list(masks).index(mask)],states[k,t,:21])
            orig=contacts[k,t]
            pts=orig[orig[:,0]==2,1:3].astype(float)
            hits=results[tag,t,mask][2]
            err=''
            if len(pts) and len(hits):
                xy=np.asarray(hits)[:,1:3]
                dist=np.linalg.norm(xy[:,None]-pts[None],axis=2)
                err=max(dist.min(0).max(),dist.min(1).max())*1e6
            endpoints.append(dict(tag=tag,ms=t*4,arm='a' if not mask else 'b',
                low_um=height[mask],solved=len(pts),geometric=len(hits),xy_error_um=err,
                presence_match=int(bool(len(pts))==bool(len(hits)))))
        total=0
        for i,name in enumerate(labels):
            bit=1<<i
            effect='';flips='';count_flips=''
            if tag=='run2':
                sub=[m for m in masks if not m&bit]
                def sw(m):return 1/(8*math.comb(7,m.bit_count()))
                effect=sum(sw(m)*(height[m|bit]-height[m]) for m in sub)
                total+=effect
                flips=sum(bool(counts[m])!=bool(counts[m|bit]) for m in sub)
                count_flips=sum(counts[m]!=counts[m|bit] for m in sub)
            effects.append(dict(tag=tag,ms=t*4,component=name,a=counts[0],a_with_b=counts[bit],
                b=counts[255],b_with_a=counts[255^bit],from_a_um=height[bit]-height[0],
                from_b_um=height[255^bit]-height[255],average_um=effect,presence_changes=flips,count_changes=count_flips))
        if tag=='run2':assert abs(total-(height[255]-height[0]))<1e-9
emit('geometry.csv',grid);emit('endpoints.csv',endpoints);emit('effects.csv',effects)
print('Verified 1240 static queries, reversed order, 16 endpoints, all factor combinations in run2')
