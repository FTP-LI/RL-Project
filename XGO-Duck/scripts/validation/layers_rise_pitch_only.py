"""Locate the first layer where the two requests converge on one motor target."""
from pathlib import Path
import csv,numpy as np,sys
out=Path(__file__).resolve().parents[2]/'records/reports/rise-pitch-only'
with np.load(out/'blend.npz') as f:
    p=f['pack'].astype(float);limits=f['limits'][2]
    assert f['names'][2]=='left_hip_pitch'
with (out/'gate.csv').open() as f:rows=list(csv.DictReader(f))
data=[]
for i,r in enumerate(rows):
    if r['role']!='pitch-only' or not r['base_entry']:continue
    k=int(r['k']);alpha=float(r['alpha'])
    assert alpha==(k-int(r['entry'])+1)/25
    prev,sent,motor,ref,plan,old,path,new=p[i,:,2]
    assert path==plan
    raw=np.array([old,new]);mix=path+alpha*(raw-path)
    clipped=np.clip(mix,*limits)
    end=prev+np.clip(clipped-prev,-.04,.04)
    assert max(abs(end-[ref,motor]))<2e-6 and abs(sent-motor)<2e-6
    change=[int(abs(a[1]-a[0])>2e-5) for a in (raw,mix,clipped,end)]
    assert change==sorted(change,reverse=True)
    same=int((clipped.min()>=prev+.04 or clipped.max()<=prev-.04))
    data.append(dict(world=int(r['world']),k=k,alpha=alpha,prev=prev,original=old,updated=new,
         mix_a=mix[0],mix_b=mix[1],limited_a=clipped[0],limited_b=clipped[1],
         sent_a=ref,sent_b=motor,request=change[0],blend=change[1],limit=change[2],issued=change[3],
         same_slew=same))
assert len(data)==192
stats=[]
for w in sorted(set(r['world'] for r in data)):
    part=[r for r in data if r['world']==w]
    assert len(part)==24
    stats.append(dict(world=w,**{k:sum(r[k] for r in part) for k in ('request','blend','limit','issued','same_slew')}))
for name,items in [('layers.csv',data),('layers-by-world.csv',stats)]:
    if '--write' in sys.argv:
        with (out/name).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=items[0],lineterminator='\n')
            wr.writeheader();wr.writerows(items)
    with (out/name).open() as f:
        for a,b in zip(csv.DictReader(f),items,strict=True):
            for k,v in b.items():assert abs(float(a[k])-float(v))<1e-7
print('Checked',len(data),'paired requests', {k:sum(x[k] for x in stats) for k in stats[0] if k!='world'})
