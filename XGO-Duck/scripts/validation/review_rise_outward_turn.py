"""Inspect outward tilt before a sustained support loss, for all planned worlds."""
from pathlib import Path
import numpy as np,json,csv,hashlib
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-outward-turn'
cfg=json.loads((root/'configs/experiments/rise_outward_turn.json').read_bytes())
def check(p,h):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    return p
for path,h in cfg['source'].items():check(root/path,h)
src=root/'records/evaluations/rise-early-integral'
meta=json.loads((src/'collection.json').read_bytes())
protocol=json.loads((root/'configs/experiments/rise_early_integral.json').read_bytes())
names=protocol['walking']['joint_names']
joints=[n for n in names if n.startswith(('left_','right_')) and not n.endswith('knee')]
with (out.parent/'rise-early-integral/focus.csv').open() as f:focus=[r for r in csv.DictReader(f) if int(r['planned'])]
assert len(focus)==30
records=[];events=[];differences=[]
def save(file,rows):
    with (out/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
for role,b in meta['branches'].items():
    folder=src/role
    with np.load(check(folder/'pre-roll-standing.npz',b['standing_sha256'])) as z:target=z['actual_target']
    with np.load(check(folder/'endpoint-contact.npz',b['contact_sha256'])) as z:fresh=z['fresh']
    frames={k:[] for k in ['qpos','angular_velocity','control']}
    for c in b['chunks']:
        if 301<=c['first']<=401:
            with np.load(check(folder/c['file'],c['sha256'])) as z:
                for k in frames:frames[k].append(z[k])
    arrays={k:np.concatenate(v) for k,v in frames.items()}
    np.testing.assert_array_equal(arrays['control'],np.arange(301,501))
    for row in [x for x in focus if x['role']==role]:
        w=int(row['world'])
        entry=row['entry']
        event=dict(role=role,world=w,complete=int(row['complete']),entry=entry,cross='',low='',low_tilt='',duration_ms='',axis='',sign='',both_feet='',head_free='')
        events.append(event)
        if not entry:continue
        a=int(entry)
        q=arrays['qpos'][a-301:a-220,w].astype(float)
        speed=arrays['angular_velocity'][a-301:a-220,w]
        qw,qx,qy,qz=q[:,3:7].T
        tilt=np.rad2deg(np.arccos(np.clip(1-2*(qx*qx+qy*qy),-1,1)))
        roll=np.rad2deg(np.arctan2(2*(qw*qx+qy*qz),1-2*(qx*qx+qy*qy)))
        pitch=np.rad2deg(np.arcsin(np.clip(2*(qw*qy-qz*qx),-1,1)))
        ks=np.flatnonzero((tilt[:-1]<=15)&(tilt[1:]>15))+1
        if len(ks):
            i=int(ks[0]);lo=i-1
            while lo and tilt[lo-1]<=tilt[lo]:lo-=1
            assert lo<i and (lo==0 or tilt[lo]<tilt[lo-1])
            n='roll' if abs(roll[i]-roll[lo])>abs(pitch[i]-pitch[lo]) else 'pitch'
            angle=roll if n=='roll' else pitch
            event.update(cross=a+i,low=a+lo,low_tilt=tilt[lo],duration_ms=20*(i-lo),axis=n,
              sign=int(np.sign(angle[i]-angle[lo])),both_feet=int(fresh[a+lo:a+i+1,w,2:].all()),
              head_free=int(not fresh[a+lo:a+i+1,w,1].any()))
        for step in range(81):
            k=step+a
            r=dict(role=role,world=w,k=k,offset=step,tilt=tilt[step],roll=roll[step],pitch=pitch[step],
                 wx=speed[step,0],wy=speed[step,1],wz=speed[step,2],left=int(fresh[k,w,2]),right=int(fresh[k,w,3]),head=int(fresh[k,w,1]))
            for joint in joints:
                j=names.index(joint)
                r[joint+'_goal']=target[k-100,w,j]
                r[joint+'_q']=q[step,7+j]
            records.append(r)
index={(r['role'],r['world'],r['offset']):r for r in records}
for e in events:
    if not e['cross']:continue
    start=e['low']-int(e['entry']);end=e['cross']-int(e['entry'])
    roles=protocol['standing_pair']['roles'] if e['role']=='early-integral' and e['world'] in cfg['focus'] else [e['role']]
    for role in roles:
        a=index[role,e['world'],start];b=index[role,e['world'],end]
        d=dict(anchor_role=e['role'],role=role,world=e['world'],start=a['k'],end=b['k'])
        for key in ['tilt','roll','pitch','wx','wy','wz']+[j+s for j in joints for s in ['_goal','_q']]:
            d[key]=float(b[key])-float(a[key])
        differences.append(d)
save('turn.csv',events)
save('motion.csv',records)
save('changes.csv',differences)
for e in events:
    if e['cross']:print(*e.values())
