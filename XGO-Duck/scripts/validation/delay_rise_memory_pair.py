"""Recheck the controller's second dwell exit and every missed terminal frame."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-memory-pair'
raw=root/'records/evaluations'/out.name
cfg=json.loads((root/'configs/experiments/rise_memory_pair.json').read_bytes())
names=cfg['walking']['joint_names']
meta=json.loads((raw/'collection.json').read_bytes())
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
wait=[]
hold=[]
for role,b in meta['branches'].items():
    folder=raw/role
    path=folder/'pivot-journal'
    for f in ['dwell-events.json','early.json']:
        assert hashlib.sha256((path/f).read_bytes()).hexdigest()==b[f]
    events=json.loads((path/'dwell-events.json').read_bytes())
    packets=json.loads((path/'early.json').read_bytes())
    for segment in b['chunks']:
        if segment['first'] not in (301,401,501):continue
        src=folder/segment['file']
        assert hashlib.sha256(src.read_bytes()).hexdigest()==segment['sha256']
        with np.load(src) as z0:
            f={k:z0[k] for k in ('qpos','qvel','angular_velocity','control','height','original_feet','active','joint_envelope_ok')}
            if segment['first']==301:
                for w in (297,677,167,465,223,439):
                    data=packets[str(w)]
                    first=data[0]['k']+17
                    jump=next((ev['control'] for ev in events[str(w)] if ev['skip']),None)
                    if jump is None:continue
                    qvel=f['qvel'][:,w,6:]
                    with np.load(path/f'measured-path-{w}.npz') as z:
                        plan=z['planned_qpos'][:,7:].astype(np.float32)
                    for k in range(first,jump+1):
                        v=qvel[k-301]
                        i=abs(v).argmax()
                        t=k-first+352
                        flat=abs(plan[t-180:200]-plan[199]).max()<1e-7
                        packet=next((x for x in data if x['k']==k),None)
                        feet=min(packet['feet']) if packet else ''
                        if k==jump:assert flat and abs(v[i])<=.1
                        else:assert not flat or feet<.1 or abs(v[i])>.1
                        wait.append(dict(role=role,world=w,k=k,clock_before=t,jump=int(k==jump),flat=int(flat),
                               lighter_foot_bw=feet,fastest_joint=names[i],speed_rad_s=float(abs(v[i]))))
            elif role=='memory-90':
                for w in (297,677,167,465,223,439):
                    for i,k in enumerate(f['control']):
                        if k>550:continue
                        xyz=f['angular_velocity'][i,w]
                        speed=np.linalg.norm(xyz)
                        angle=np.degrees(np.arccos(np.clip(1-2*sum(f['qpos'][i,w,4:6].astype(float)**2),-1,1)))
                        other=(angle<=15 and abs(f['height'][i,w]-.139158)<=.02 and f['original_feet'][i,w].all()
                             and f['active'][i,w] and f['joint_envelope_ok'][i,w])
                        hold.append(dict(world=w,k=k,tilt_deg=angle,speed_rad_s=speed,wx=xyz[0],wy=xyz[1],wz=xyz[2],
                            other_criteria=int(other),speed_ok=int(speed<=1.),stable=int(other and speed<=1.)))
save('wait.csv',wait)
save('terminal.csv',hold)

with (out/'motion.csv').open() as fp:source=list(csv.DictReader(fp))
for w in (297,677,167,465,223,439):
    print(w,[r['k'] for r in wait if r['world']==w and r['jump']],sum(r['stable'] for r in hold if r['world']==w))
    measured=[int(x['stable']) for x in source if x['role']=='memory-90' and x['world']==str(w) and 401<=int(x['k'])<=550]
    assert measured==[x['stable'] for x in hold if x['world']==w]
