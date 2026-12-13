"""Align all available standing handoffs on recorded states. No controller changes."""
from pathlib import Path
import numpy as np,json,csv,hashlib
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-entry-motion'
cfg=json.loads((root/'configs/experiments/rise_entry_motion.json').read_bytes())
def check(p,h):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    return p
for path,h in cfg['source'].items():check(root/path,h)
src=root/'records/evaluations/rise-early-integral'
meta=json.loads((src/'collection.json').read_bytes())
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
focus=read(out.parent/'rise-outward-turn/turn.csv')
early=read(out.parent/'rise-early-integral/early.csv')
worlds=read(out.parent/'rise-early-integral/worlds.csv')
records=[];timing=[];initial=[]
for role,b in meta['branches'].items():
    folder=src/role
    frames={k:[] for k in ['qpos','angular_velocity','control']}
    for c in b['chunks']:
        if c['last']<300 or c['first']>550:continue
        with np.load(check(folder/c['file'],c['sha256'])) as z:
            mask=(z['control']>=300)&(z['control']<=550)
            for k in frames:frames[k].append(z[k][mask])
    a={k:np.concatenate(v) for k,v in frames.items()}
    np.testing.assert_array_equal(a['control'],np.arange(300,551))
    for x in focus:
        if x['role']!=role:continue
        w=int(x['world'])
        u=next(r for r in worlds if r['role']==role and r['world']==str(w))
        assert u['entry']==x['entry'] and u['complete']==x['complete']
        def pose(k):
            h,i,j,l=a['qpos'][k-300,w,3:7].astype(float)
            roll=np.rad2deg(np.arctan2(2*(h*i+j*l),1-2*(i*i+j*j)))
            pitch=np.rad2deg(np.arcsin(np.clip(2*(h*j-l*i),-1,1)))
            tilt=np.rad2deg(np.arccos(np.clip(1-2*(i*i+j*j),-1,1)))
            v=a['angular_velocity'][k-300,w].astype(float)
            return dict(k=k,roll=roll,pitch=pitch,tilt=tilt,wx=v[0],wy=v[1],wz=v[2],speed=np.linalg.norm(v))
        event=next(t for t in early if t['role']==role and t['world']==str(w))
        initial.append(dict(role=role,world=w,entry=x['entry'],complete=x['complete'],left=event['left_bw'],right=event['right_bw'],enabled=event['enabled'],**pose(int(event['k']))))
        if not x['entry']:continue
        k0=int(x['entry'])
        for t in range(-10,101):
            records.append(dict(role=role,world=w,offset=t,**pose(k0+t)))
        seq=records[-101:]
        high=[r['offset'] for r in seq if r['speed']>1.]
        start=next((t for t in range(92) if max(z['speed'] for z in seq[t:t+10])<=1.),'')
        timing.append(dict(role=role,world=w,entry=k0,budget=401-k0,last=high[-1] if high else '',first_ten=start,
            roll=seq[0]['roll'],pitch=seq[0]['pitch'],speed=seq[0]['speed'],
            excess=sum(pose(k)['speed']>1 for k in range(401,551)),terminal=u['terminal'],complete=u['complete']))
assert len(initial)==30 and len(timing)==24 and len(records)==2664
save('initial.csv',initial);save('timing.csv',timing);save('motion.csv',records)
print(len(records),'states',len(timing),'handoffs')
