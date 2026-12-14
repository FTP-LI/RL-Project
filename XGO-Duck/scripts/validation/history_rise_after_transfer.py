"""Test the proposed ordering against past original runs. No new policy evaluation."""
from pathlib import Path
from itertools import product
from functools import lru_cache
import numpy as np
import csv,sys,io,json,hashlib
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-after-transfer'
def rows(f):return list(csv.DictReader(f.read_text(encoding='utf8').splitlines()))
def emit(name,seq):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(seq[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(seq)
    f=out/name
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='')
    assert f.read_text(encoding='utf8')==buf.getvalue()
def read(p):return json.loads(p.read_bytes())
def sha(x):return hashlib.sha256(x).hexdigest()
@lru_cache(None)
def sources(src):
    folder=out.parent/src
    return {(r['role'],int(r['world'])):r for r in rows(folder/'focus.csv')},dict(np.load(folder/'excerpt.npz'))
@lru_cache(1)
def commands(src,role):
    node=read(base/'project.json')['goal_execution'][src.replace('-','_')]
    p=base/node['collection']
    assert sha(p.read_bytes())==node['collection_sha256']
    b=read(p)['branches'][role]
    file=p.parent/role/'pre-roll-standing.npz'
    assert sha(file.read_bytes())==b['standing_sha256']
    with np.load(file) as z:return z['actual_target']
def cross(v,c):
    a=np.flatnonzero(np.convolve((v>=c).astype(int),np.ones(3,int),'valid')==3)
    return int(a[0]) if len(a) else None
def cmp(q,v,cmd):
    q=q[:,[3,12]];cmd=cmd[:,[3,12]]
    def first(x):return cross(np.abs(x).max(1),.04)
    t=first(cmd);k=int(np.argmax(np.abs(cmd[t]))) if t is not None else None
    return dict(target=t,joint=['left','right'][k] if k is not None else '',signed=float(cmd[t,k]) if k is not None else '',
                angle=first(q),same_angle=cross(np.abs(q[:,k]),.04) if k is not None else None,speed=cross(np.abs(v),.5))
records=[r for r in rows(out.parent/'handoff-path-origin/history.csv') if r['role'].startswith('selected-')]
assert len(records)==68
data=[]
file=out/'history.npz'
if '--export' not in sys.argv:archive=dict(np.load(file))
for i,row in enumerate(records):
    src=row['source'];role=row['role'];w=int(row['world']);k=int(row['k'])
    focus,z=sources(src)
    j=z['roles'].tolist().index(role);l=z['worlds'].tolist().index(w)
    q=z['qpos'][j,:,l]
    assert sha(q.tobytes())==row['track']
    ref=focus[role,w]
    assert int(ref['entry'])==k
    if '--export' in sys.argv:
        cmd=commands(src,role)[k-100:k-51,w][:,:]
        f=base/'records/evaluations'/src/role
        speeds=[]
        for part in sorted(f.glob('trace-*.npz')):
            with np.load(part) as tr:
                sel=(tr['control']>=k)&(tr['control']<=k+48)
                if sel.any():speeds.extend(np.linalg.norm(tr['angular_velocity'][sel,w,:].astype(float),axis=1))
        speed=np.array(speeds)
    else:cmd=archive['target'][i];speed=archive['speed'][i]
    assert cmd.shape==(49,14) and speed.shape==(49,)
    data.append(dict(id=i,source=src,world=w,entry=k,hold=int(ref['stable_controls']),target=cmd,angle=q[k-101:k-52,7:],speed=speed))
if '--export' in sys.argv:np.savez_compressed(file,**{k:np.stack([d[k] for d in data]) for k in ('target','speed')})
pairs=[]
for a,b in product(data,repeat=2):
    if a['world']!=b['world'] or a['hold']!=150 or b['hold']==150:continue
    pairs.append(dict(world=a['world'],passed=a['id'],missed=b['id'],gap=b['entry']-a['entry'],
                    **cmp(*[b[n].astype(float)-a[n] for n in ('angle','speed','target')])))
emit('historical-pairs.csv',pairs)
summary=[]
with np.load(out/'signals.npz') as z:screen=z['angle'][:,:,[3,12]]
def same(r):
    if not r['knee_target_joint']:return None
    k=['left_knee','right_knee'].index(r['knee_target_joint'])
    return cross(np.abs(screen[int(r['passed']),:,k].astype(float)-screen[int(r['missed']),:,k]),.04)
for batch in ['screen','history']:
    data0=pairs if batch=='history' else [dict(world=int(r['world']),gap=int(r['entry_gap']),same_angle=same(r),target=int(r['knee_target']) if r['knee_target'] else None,signed=r['knee_target_signed'],speed=int(r['speed']) if r['speed'] else None,angle=int(r['knee_angle']) if r['knee_angle'] else None) for r in rows(out/'pairs.csv') if r['width']=='3']
    for band in ['within4','all']:
        for w in [677,297,439,0]:
            subset=[r for r in data0 if (not w or r['world']==w) and (band=='all' or abs(r['gap'])<=4)]
            ok=[r for r in subset if r['speed'] is not None and r['target'] is not None and r['target']<r['speed']]
            neg=[r for r in ok if float(r['signed'])<0]
            order=[r for r in neg if r['same_angle'] is not None and r['target']<r['same_angle']<r['speed']]
            summary.append(dict(batch=batch,window=band,world=w or 'all',pairs=len(subset),target_first=len(ok),lower_target=len(neg),ordered=len(order)))
emit('orders.csv',summary)
print('Verified',len(records),'original records and',len(pairs),'historical comparisons')

# Exploratory joint-by-joint check. Require the measured difference to have the same sign as the command.
names=read(base/'records/experiments/rise-knee-clock/parameters.json')['walking']['joint_names']
with np.load(out/'signals.npz') as z:current=dict(z)
joints=[]
for batch in ['screen','history']:
    group=pairs if batch=='history' else [dict(world=int(r['world']),passed=int(r['passed']),missed=int(r['missed']),gap=int(r['entry_gap']),speed=int(r['speed']) if r['speed'] else None) for r in rows(out/'pairs.csv') if r['width']=='3']
    def series(n,i):return (data[i][n] if batch=='history' else current[n][i]).astype(float)
    for i,name in enumerate(names):
        for w in [677,297,439]:
            sub=[r for r in group if abs(r['gap'])<=4 and r['world']==w]
            pos=neg=0
            for rec in sub:
                def channel(n):return (series(n,rec['missed'])-series(n,rec['passed']))[:,i]
                q,cmd=channel('angle'),channel('target')
                t=cross(abs(cmd),.04);a=cross(abs(q),.04)
                if None in (t,a,rec['speed']) or not t<a<rec['speed']:continue
                if cmd[t]*q[a]>0:
                    if cmd[t]>0:pos+=1
                    else:neg+=1
            joints.append(dict(batch=batch,joint=name,world=w,pairs=len(sub),higher=pos,lower=neg))
emit('joints.csv',joints)
