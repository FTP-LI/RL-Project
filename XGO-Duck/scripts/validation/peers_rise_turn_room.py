"""Compare archived full standing windows, keeping physical and handoff clocks distinct."""
from pathlib import Path
import hashlib,json,csv,sys
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-turn-room'
src=out.parent/'rise-pitch-repeat'
m=json.loads((src/'receipt.json').read_bytes())
assert hashlib.sha256((src/'states.npz').read_bytes()).hexdigest()==m['packet_hash']
def rows(f):
    with f.open() as h:return list(csv.DictReader(h))
def emit(name,items):
    p=out/(name+'.csv')
    if '--write' in sys.argv:
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
            w.writeheader();w.writerows(items)
    for a,b in zip(items,rows(p),strict=True):
        for k,v in a.items():
            if isinstance(v,str):assert v==b[k]
            else:assert abs(v-float(b[k]))<1e-6
with np.load(src/'states.npz') as raw:z=dict(raw)
q=z['q'];v=z['v'];lo,hi=z['limits'].T
tilt=np.degrees(np.arccos(np.clip(1-2*(q[...,4:6].astype(float)**2).sum(-1),-1,1)))
speed=np.linalg.norm(v[...,3:6],axis=-1)
joint=((q[...,7:]>=lo-np.deg2rad(2))&(q[...,7:]<=hi+np.deg2rad(2))).all(-1)
passed=(tilt<=15)&(speed<=1)&(abs(q[...,2]-.139158)<=.02)&z['feet'].all(-1)&joint
summary={(r['role'],int(r['world'])):int(r['stable']) for r in rows(src/'summary.csv')}
poses={int(r['world']):r for r in rows(out.parent/'rise-pitch-guard'/'worlds.csv') if r['role']=='selected-first'}
a,b,c,d=np.moveaxis(q[...,3:7].astype(float),-1,0)
up=np.stack([2*(b*d-a*c),2*(c*d+a*b),a*a-b*b-c*c+d*d],axis=-1)/(a*a+b*b+c*c+d*d)[...,None]
yaw=(up*v[...,3:6]).sum(-1)
reps=[j for j,key in enumerate(m['order']) if key.startswith('pitch-')]
assert len(reps)==4 and m['snapshot']['clock']==349
peers=[];selected=[]
for i,w in enumerate(m['worlds']):
    counts=[int(passed[j,-150:,i].sum()) for j in reps]
    assert all(x==summary[m['order'][j],w] for x,j in zip(counts,reps))
    r=poses[w];same=r['requested']==r['actual']=='supine'
    ref=same and min(counts)==150
    selected.append(dict(world=w,requested=r['requested'],actual=r['actual'],reference=int(ref),**{f'run{j+1}':n for j,n in enumerate(counts)}))
    if ref:peers.append(w)
assert peers==[167,223,465] and poses[297]['actual']==poses[297]['requested']=='supine'
samples=[];idx={}
for j in reps:
    for w in [297]+peers:
        i=m['worlds'].index(w)
        offsets=z['offset'][j,:,i];on=np.flatnonzero(offsets>=0)
        zero=int(349+on[0]-offsets[on[0]])
        np.testing.assert_array_equal(offsets[on],349+on-zero)
        for t in range(0,401-349+1):
            x=z['obs'][j,t,i].astype(float)
            row=dict(run=m['order'][j],world=w,k=349+t,offset=349+t-zero,zero=zero,tilt=tilt[j,t,i],
                signed_yaw=yaw[j,t,i],est=-x[:3]@x[3:6]/np.linalg.norm(x[3:6]),speed=speed[j,t,i],head=int(z['head'][j,t,i]),
                left=z['loads'][j,t,i,1],right=z['loads'][j,t,i,2])
            for k in [0,1,2,9,10,11]:
                name=['yaw','roll','pitch'][k%9]
                label=('left_' if k<9 else 'right_')+name
                row[label+'_cmd']=z['received'][j,t,i,k];row[label+'_rate']=v[j,t,i,6+k]
            samples.append(row)
            if t+349<385 and t+349>=zero:
                for clock in ['k','offset']:
                    idx.setdefault((clock,row[clock]),[]).append(row)
windows=[]
for (clock,t),seq in sorted(idx.items()):
    if len(seq)!=16 or max(r['tilt'] for r in seq)>15:continue
    case=[r for r in seq if r['world']==297];ref=[r for r in seq if r['world']!=297]
    row=dict(clock=clock,t=t,first_k=min(r['k'] for r in case),last_k=max(r['k'] for r in case))
    for field in ['signed_yaw','est','speed','left','right','left_yaw_rate','right_yaw_rate','left_pitch_rate','right_pitch_rate','left_roll_rate','right_roll_rate']:
        for grp,part in [('case',case),('peer',ref)]:
            vals=[r[field] for r in part]
            row[field+'_'+grp+'_min']=min(vals);row[field+'_'+grp+'_max']=max(vals)
    row['case_min_abs_yaw']=min(abs(x['signed_yaw']) for x in case)
    row['peer_max_abs_yaw']=max(abs(x['signed_yaw']) for x in ref)
    windows.append(row)
assert windows
emit('selection',selected);emit('peers',samples);emit('windows',windows)
print('Verified',len(samples),'samples,',len(windows),'matched times and 40 terminal windows')
