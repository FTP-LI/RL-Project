"""Read signals at state k. The target sent at k can affect only later states."""
from pathlib import Path
import csv,json
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-yaw-window'
src=out.with_name('rise-early-integral')
cache=root/'records/evaluations'/out.name
cfg=json.loads((root/'configs/experiments/rise_early_integral.json').read_bytes())
names=cfg['walking']['joint_names']
left,right=[names.index(x+'_hip_yaw') for x in ('left','right')]
with (src/'focus.csv').open() as f:focus=list(csv.DictReader(f))
def write(file,rows):
    with (out/file).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
def first(steps,mask):
    return next((int(k) for k in steps if mask[k-300]),'')
rows=[];summary=[]
for role in cfg['standing_pair']['roles']:
    b=dict(np.load(cache/(role+'.npz')))
    np.testing.assert_allclose(b['angular_velocity'],b['qvel'][:,:,3:6],atol=4e-6,rtol=0)
    for i,w in enumerate(b['worlds']):
        line=next(r for r in focus if r['role']==role and int(r['world'])==w)
        entry=int(line['entry'])
        xyz=b['angular_velocity'][:,i]
        speed=np.linalg.norm(xyz,axis=-1)
        feet=b['original_feet'][:,i]
        head=b['head_contact'][:,i]
        targets=b['target'][:,i]
        pos=b['qpos'][:,i,7:]
        vel=b['qvel'][:,i,6:]
        after=range(entry,551)
        loss=first(after,~feet.all(1))
        high=[k for k in after if speed[k-300]>1.]
        peak=np.argmax(abs(xyz[entry-300:entry-239,2]))+entry
        summary.append(dict(role=role,world=w,entry=entry,available_before_401=401-entry,
           first_loss=loss,wz_on_loss=xyz[loss-300,2] if loss else '',first_head=first(after,head),
           peak_abs_z_k_0_60=peak,peak_abs_z_0_60=abs(xyz[peak-300,2]),
           last_speed_gt1=high[-1],last_relative=high[-1]-entry,
           speed_misses_401_550=sum(k>=401 for k in high),terminal_frames=line['stable_controls'],complete=line['complete']))
        for k in range(entry-5,551):
            j=k-300
            row=dict(role=role,world=w,k=k,offset=k-entry,wx=xyz[j,0],wy=xyz[j,1],wz=xyz[j,2],
              speed=speed[j],left=int(feet[j,0]),right=int(feet[j,1]),head=int(head[j]))
            for name,joint in [('left',left),('right',right)]:
                row[name+'_target']=targets[j,joint]
                row[name+'_angle']=pos[j,joint]
                row[name+'_velocity']=vel[j,joint]
            rows.append(row)
write('angles.csv',rows)
write('events.csv',summary)
for row in summary[-6:]:print(*row.values())
