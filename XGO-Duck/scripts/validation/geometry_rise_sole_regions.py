"""Reconcile static GPU contacts and analytic rear-outer vertex height at each substitution."""
from regions_rise_sole_regions import *
import gzip,math
cfg=read(root/'configs/experiments/rise_sole_regions.json')
f=out/'geometry.json.gz'
if '--export' in sys.argv:
    f.write_bytes((root/'records/evaluations'/out.name/f.name).read_bytes())
    sys.argv.append('--write')
if '--write' in sys.argv:(out/'geometry.sha256').write_text(sha(f)+'\n',encoding='utf8')
assert sha(f)==(out/'geometry.sha256').read_text().strip()
z=json.loads(gzip.decompress(f.read_bytes()))
assert z['clock']==[175,875] and z['steps']==0 and len(z['queries'])==cfg['query_count']==3056
assert z['groups']==[[0,2],[2,3],[3,7],[7,9],[9,10],[10,11],[11,12],[12,21]]
labels=['xy','height','orientation','hip_yaw_roll','pitch','knee','ankle','others']
singles=sorted({0,255,*[1<<j for j in range(8)],*[255^(1<<j) for j in range(8)]})
results={};order=[[],[]]
for rep,tag,w,t,mask,x,y,hits in z['queries']:
    assert w==677 and t in (13,14)
    key=(tag,t,mask)
    order[rep].append(key)
    item=(x,y,hits)
    if rep:assert results[key]==item,key
    else:
        assert key not in results
        results[key]=item
assert order[0]==order[1][::-1]
effects=[];endpoints=[];grid=[]
for tag in cfg['tags']:
    source=load(tag)
    for j,(a,b) in enumerate([(0,1),(3,2)],1):
        label=tag+str(j)
        for t in (13,14):
            first,last=source['sub'][[a,b],t-10,:21]
            full=label.endswith('a1') and t==14
            masks=range(256) if full else singles
            q=np.repeat(first[None],len(masks),axis=0).astype(float)
            clouds={};counts={};active={}
            for l,mask in enumerate(masks):
                for i,(lo,hi) in enumerate(z['groups']):
                    if mask&(1<<i):q[l,lo:hi]=last[lo:hi]
                x,y,hits=results[label,t,mask]
                np.testing.assert_array_equal(q[l,:2],[x,y])
                hits=np.array(hits)
                assert hits.ndim==2 and hits.shape[1]==6
                clouds[mask]=hits[:,1:3]
                counts[mask]=len(hits)
                active[mask]=int((contacts(q[l:l+1],hits[None])==1).any())
            points=corners(q,np.zeros((len(q),20)))[2]
            height=dict(zip(masks,points[:,1,2]*1e6))
            for l,mask in enumerate(masks):
                grid.append(dict(label=label,ms=t*4,mask=mask,rear_out_um=height[mask],rear_out_contact=active[mask],
                    set_from_base_mm=distance(clouds[0],clouds[mask]),set_from_change_mm=distance(clouds[255],clouds[mask])))
            for mask,k in [(0,a),(255,b)]:
                np.testing.assert_array_equal(q[list(masks).index(mask)],source['sub'][k,t-10,:21])
                pts0=patch(source['contacts'][k,t-10])
                err=distance(pts0,clouds[mask])
                endpoints.append(dict(label=label,ms=t*4,source='base' if mask==0 else 'change',
                    low_um=height[mask],solved=len(pts0),geometric=counts[mask],error_mm=err,
                    rear_out_contact=active[mask]))
            total=0
            for i,name in enumerate(labels):
                bit=1<<i
                effect='';flips='';c10='';c20='';c30=''
                if full:
                    sub=[m for m in masks if not m&bit]
                    def sw(m):return 1/(8*math.comb(7,m.bit_count()))
                    effect=sum(sw(m)*(height[m|bit]-height[m]) for m in sub)
                    total+=effect
                    flips=sum(active[m]!=active[m|bit] for m in sub)
                    distances=np.array([distance(clouds[m],clouds[m|bit]) for m in sub])
                    c10,c20,c30=[int((distances>threshold).sum()) for threshold in (10,20,30)]
                effects.append(dict(label=label,ms=t*4,component=name,from_base_mm=distance(clouds[0],clouds[bit]),
                    from_change_mm=distance(clouds[255],clouds[255^bit]),
                    from_base_um=height[bit]-height[0],from_change_um=height[255^bit]-height[255],
                    mean_effect_um=effect,outer_flips=flips,over10=c10,over20=c20,over30=c30))
            if full:assert abs(total-(height[255]-height[0]))<1e-8
emit('geometry.csv',grid);emit('endpoints.csv',endpoints);emit('effects.csv',effects)
print('Verified 3056 queries, 64 endpoints, max distance mm',max(x['error_mm'] for x in endpoints))
