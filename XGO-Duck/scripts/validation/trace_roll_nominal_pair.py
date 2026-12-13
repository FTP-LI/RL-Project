"""Separate contact and lateral losses at the assigned scenes' first effective-angle peak."""
from pathlib import Path
import hashlib
import csv
import json
import numpy as np
from roll_metrics import rotation

root=Path(__file__).resolve().parents[2]
spec=json.loads((root/'configs/experiments/roll_nominal_pair.json').read_bytes())
src=root/'records/evaluations/accepted-route-nominal'
ref=root/'records/reports/accepted-route-nominal'
out=ref.with_name('roll-nominal-pair')
for path,expected in spec['source'].items():
    assert hashlib.sha256((root/path).read_bytes()).hexdigest()==expected
with (ref/'roll.csv').open() as fp:
    base=[r for r in csv.DictReader(fp) if float(r['friction'])==1 and r['command']=='turn-left' and int(r['entry'])]
with (ref/'angles.csv').open() as fp:
    detail={(r['role'],int(r['world']),int(r['k'])):r for r in csv.DictReader(fp) if float(r['friction'])==1}


def save(name,rows):
    with (out/name).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


events=[]
cohort=[]
for role in ['selected-first','selected-repeat']:
    folder=src/role
    scene=[r for r in base if r['role']==role]
    ids=[int(r['world']) for r in scene]
    keys=['quaternion','ground_contact','head_contact','foot_contact','height','angular_velocity','head_penetration_m']
    with np.load(folder/'trace-0501-0600.npz') as z,np.load(folder/'trace-0601-0700.npz') as y:
        np.testing.assert_array_equal(np.r_[z['control'][-1:],y['control']],np.arange(600,701))
        data={key:np.concatenate([z[key][-1:,ids],y[key][:,ids]]) for key in keys}
    R=rotation(data['quaternion'])
    lateral=np.maximum(np.linalg.norm(R[:,:,:2,1],axis=-1),1e-6)
    forward=(R[:,:,0,0]*R[:,:,1,1]-R[:,:,1,0]*R[:,:,0,1])/lateral
    pitch=np.arctan2(-R[:,:,2,0],forward)
    delta=np.rad2deg((np.diff(pitch,axis=0,prepend=pitch[:1])+np.pi)%(2*np.pi)-np.pi)
    angle=delta.cumsum(axis=0)
    ground=data['ground_contact']
    flat=np.clip((.866-abs(R[:,:,2,1]))/(.866-.5),0.,1.)
    missed=np.maximum(0.,delta)*(~ground)
    side=np.maximum(0.,delta)*ground*(1-flat**2*(3-2*flat))
    score=angle-(missed+side).cumsum(axis=0)
    for j,(w,b) in enumerate(zip(ids,scene)):
        stop=int(b['peak_k'])-600
        assert 46<=stop<=100,(w,stop)
        np.testing.assert_allclose(score[stop,j],float(b['peak_deg']),rtol=0,atol=.000002)
        off=np.flatnonzero(~ground[24:47,j])+24
        assert len(off)==int(b['off624_646'])
        cohort.append(dict(role=role,world=w,stage=b['stage'],peak_k=600+stop,angle=angle[stop,j],effective=score[stop,j],
             gap_steps=' '.join(str(int(i+600)) for i in off),gap_count=len(off),window_loss=missed[24:47,j].sum(),
             outside_loss=missed[:24,j].sum()+missed[47:stop+1,j].sum(),side_loss=side[:stop+1,j].sum()))
        if w not in spec['ids']:
            continue
        for i in range(stop+1):
            row=detail[role,w,i+600]
            np.testing.assert_allclose([angle[i,j],missed[i,j],side[i,j],score[i,j]],
                [float(row[k]) for k in ['angle','no_contact','side','effective']],atol=.000001,rtol=0)
            events.append(dict(role=role,world=w,k=600+i,ground=int(ground[i,j]),head=int(data['head_contact'][i,j]),
              left=int(data['foot_contact'][i,j,0]),right=int(data['foot_contact'][i,j,1]),
              height_mm=1000*float(data['height'][i,j]),head_depth_mm=1000*float(data['head_penetration_m'][i,j]),
              omega_y=float(data['angular_velocity'][i,j,1]),pitch_delta_deg=delta[i,j],missed_deg=missed[i,j],
              side_deg=side[i,j],effective_deg=score[i,j]))
        print(role,w,cohort[-1]['gap_steps'],round(cohort[-1]['window_loss'],3),round(cohort[-1]['outside_loss'],3),round(cohort[-1]['side_loss'],3))
save('contacts.csv',events)
save('left-turn.csv',cohort)
