"""Read geometric angle, airborne and lateral losses from left-turn assigned scenes, including all angle shortfalls."""
import numpy as np
from roll_support_delay_route import OUT,ROOT,read,verified,table,Sequence,STATE_FIELDS,STAGE
from roll_landing_latch import RollLandingLatch
from roll_metrics import rotation
import sys
ids=[85,140,450,649,774,885]
if (OUT/'roll.csv').exists():
    import csv
    with (OUT/'roll.csv').open() as f:
        ids=sorted(set(ids)|{int(r['world']) for r in csv.DictReader(f) if r['stage']=='angle' and r['command']=='turn-left'})
def run(stage,role,preview):
    src=ROOT/'records/evaluations'/stage
    plan=read(src/'protocol.json')
    assert set(ids)<=set(plan['seven_command']['groups']['turn-left'])
    folder=src/role
    files=[folder/f'trace-{k+1:04d}-{k+100:04d}.npz' for k in (500,600,700,800,900,1000)]
    if not preview:
        entries={z['file']:z['sha256'] for z in read(src/'collection.json')['branches'][role]['chunks']}
        for p in files:verified(p,entries[p.name])
    gate=RollLandingLatch(plan['roll_route']['roll']['criteria'],len(ids))
    result=[]
    for path in files:
        with np.load(path) as z:
            keep=(z['control']>=600)&(z['control']<=1050)
            data={key:z[key][keep][:,ids] for key in (*STATE_FIELDS,'mode','roll_phase')}
            clock=z['control'][keep]
        for index,k in enumerate(clock):
            frame={key:data[key][index] for key in STATE_FIELDS}
            if k==600:admitted=data['roll_phase'][index]==1
            frame['active']=frame['active'] & admitted
            old=np.rad2deg(gate.angle)
            gate.advance(frame)
            angle=np.rad2deg(gate.angle);support=np.rad2deg(gate.supported)
            gap=np.maximum(0,angle-old)*(~frame['ground_contact'])
            lateral=abs(rotation(frame['quaternion'])[:,2,1])
            flat=np.clip((.866-lateral)/.366,0,1)
            side=np.maximum(0,angle-old)*frame['ground_contact']*(1-flat**2*(3-2*flat))
            for j,w in enumerate(ids):
                if not admitted[j]:continue
                result.append(dict(friction=plan['composition']['foot_friction'],role=role,world=w,k=k,
                  grounded=int(frame['ground_contact'][j]),head=int(frame['head_contact'][j]),angle=round(angle[j],7),
                  no_contact=round(gap[j],7),side=round(side[j],7),effective=round(min(angle[j],support[j]),7)))
    return result
if __name__=='__main__':
    preview='--preview' in sys.argv
    allrows=[]
    for stage in [STAGE]:
        for role in ['selected-first','selected-repeat']:
            if preview and stage==STAGE and role=='selected-repeat':continue
            rows=run(stage,role,preview)
            for w in ids:
                u=[x for x in rows if x['world']==w]
                if not u:continue
                peak=max(u,key=lambda x:x['effective'])
                block=[x for x in u if x['k']<=peak['k']]
                print(stage,role,w,peak['k'],round(float(peak['angle']),3),round(float(peak['effective']),3),[(int(x['k']),round(float(x['no_contact']),2)) for x in block if x['no_contact']>0][:10])
                allrows.extend(block)
    if not preview:table(OUT/'angles.csv',allrows)
