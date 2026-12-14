"""Compare solved contact loads with the separately refreshed decision-time loads after knee holds."""
from pathlib import Path
import csv,sys,json,hashlib
import numpy as np
base=Path(__file__).resolve().parents[2]
src=base/'records/reports/rise-knee-balance'
out=src.parent/'rise-after-hold'
c=json.loads((base/'configs/experiments/rise_after_hold.json').read_bytes())
for name,h in c['inputs'].items():
    b=(base/name).read_bytes()
    assert h in (hashlib.sha256(b).hexdigest(),hashlib.sha256(b.replace(b'\r\n',b'\n')).hexdigest())
def read(f):
    with f.open() as v:return list(csv.DictReader(v))
def check(name,rows):
    file=out/name
    if '--write' in sys.argv:
        with file.open('w',newline='') as f:
            a=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            a.writeheader();a.writerows(rows)
    assert read(file)==[{k:str(v) for k,v in row.items()} for row in rows]
with np.load(src/'solver.npz') as z:s=dict(z)
with np.load(src/'handoff-traces.npz') as z:d=dict(z)
roles=d['roles'].tolist();assert roles==c['roles']
entries={(r['role'],int(r['world'])):int(r['entry']) for r in read(src/'handoff.csv') if r['entry']}
scored={(r['role'],int(r['world'])):r for r in read(src/'focus.csv')}
gates=read(src/'gate.csv')
effects=read(src/'effects.csv')
assert len(effects)==len({x['world'] for x in gates if int(x['held'])})==6
ms=c['dt_ms'];dec=c['control_ms']//ms;after=c['after_ms']//ms;period=c['window_ms']//ms
assert ms==4 and dec==period==5
np.testing.assert_array_equal(s['v'][:,4::dec,: ,1:4],d['v'][:,1:,:,3:6])
def first(flags,start=0,n=1):
    x=np.flatnonzero(np.convolve(flags[start:].astype(int),np.ones(n),mode='valid')==n)
    return ms*(start+int(x[0])) if len(x) else ''
def rnd(x):return round(float(x),6)
events=[];ticks=[];contrast=[]
for row in effects:
    w=int(row['world']);j=d['worlds'].tolist().index(w)
    delta=int(row['step'])-entries[roles[2],w]
    anchors=[entries[role,w]+delta for role in roles]
    pos=np.array([(k-341)*dec-1 for k in anchors])
    assert min(pos)>0
    n=445-max(pos)
    def align(a):return np.stack([a[i,t:t+n,j] for i,t in enumerate(pos)])
    bw=align(s['solved']);omega=align(s['v'])[:,:,1:4].astype(float)
    height=align(s['q'])[:,:,0].astype(float)
    speed=np.linalg.norm(omega,axis=2)
    assert n>200
    for i,(k,role) in enumerate(zip(anchors,roles)):
        b=bw[i];vel=speed[i];h=height[i]
        e=dict(world=w,role=role,k=k,side=row['joint'],end_ms=(n-1)*ms,complete=scored[role,w]['complete'])
        for key,mask in [('left',b[:,1]<.10),('right',b[:,2]<.10),('head',b[:,0]>0),('fast',vel>1),('slow',vel<=1),('both',np.min(b[:,1:],axis=1)>=.10)]:
            e[key+'_first']=first(mask)
            e[key+'_20']=first(mask,0,period)
            e[key+'_after']=first(mask,after,period)
        rec=e['slow_after']
        e['fast_again']=first(vel>1,rec//ms+period,period) if rec!='' else ''
        e['height120']=rnd(1000*(h[after]-h[0]))
        e['speed120']=rnd(vel[after])
        events.append(e)
        for t in range(0,n,dec):
            ix=k-341+t//dec
            f=d['bw'][i,ix,j]
            ticks.append(dict(world=w,role=role,k=ix+341,ms=t*ms,left=rnd(b[t,1]),right=rnd(b[t,2]),head=rnd(b[t,0]),
                fresh_left=rnd(f[1]),fresh_right=rnd(f[2]),fresh_head=rnd(f[0]),speed=rnd(vel[t]),
                x=rnd(omega[i,t,0]),y=rnd(omega[i,t,1]),z=rnd(omega[i,t,2]),height_mm=rnd(1000*h[t])))
    for t in range(0,n,dec):
        x=dict(world=w,ms=t*ms)
        for label,v in [('omega',omega),('feet',bw[:,:,1:]),('height_mm',height[:,:,None]*1000)]:
            for pair,a,b in [('ab',0,1),('ac',0,2),('bc',1,2)]:
                x[label+'_'+pair]=rnd(np.linalg.norm(v[a,t]-v[b,t]))
        contrast.append(x)
check('events.csv',events);check('ticks.csv',ticks);check('spread.csv',contrast)
print('Verified',len(events),'alignments',len(ticks),'control states',len(contrast),'paired times')

# Additional descriptive check: local spin and gravity-aligned spin use different axes.
axes=[];windows=[]
for e in events:
    i=roles.index(e['role']);w=e['world'];j=d['worlds'].tolist().index(w)
    at=e['k']-341
    u=d['q'][i,at:,j,3:7].astype(float)
    u/=np.linalg.norm(u,axis=1)[:,None]
    a,b,y,z=u.T
    vertical=np.stack([2*(b*z-a*y),2*(y*z+a*b),1-2*(b*b+y*y)],axis=1)
    vel=d['v'][i,at:,j,3:6].astype(float)
    spin=np.einsum('ij,ij->i',vel,vertical)
    tip=np.sqrt(np.maximum(0,(vel**2).sum(1)-spin**2))
    load=d['bw'][i,at:,j]
    for l,(v,m,t) in enumerate(zip(spin,tip,load)):
        axes.append(dict(role=e['role'],world=w,k=e['k']+l,ms=l*20,vertical=rnd(v),perpendicular=rnd(m),local_z=rnd(vel[l,2]),min_foot=rnd(min(t[1:])),head=rnd(t[0])))
    def sustained(mask):
        frames=np.flatnonzero(np.convolve(mask[6:].astype(int),np.ones(3),mode='valid')==3)
        return int((frames[0]+6)*20) if len(frames) else ''
    neg=sustained(spin<-1)
    windows.append(dict(role=e['role'],world=w,complete=e['complete'],negative_ms=neg,positive_ms=sustained(spin>1),
        turning_ms=sustained(tip>1),left=e['left_20'],right=e['right_20'],head=e['head_20'],
        left_at_neg=rnd(load[neg//20,1]) if neg!='' else '',right_at_neg=rnd(load[neg//20,2]) if neg!='' else ''))
check('axes.csv',axes);check('windows.csv',windows)
print('Vertical and perpendicular rates checked for',len(axes),'frames')
