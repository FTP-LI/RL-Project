"""Compare tilt direction with angular speed in each rollout at the standing handoff."""
import csv
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-early-integral'
def get(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
focus=get('focus.csv')
motion={(r['role'],int(r['world']),int(r['k'])):r for r in get('motion.csv')}
rows=[]
for w in (297,677,223,439):
    for t in focus:
        if int(t['world'])!=w:continue
        role=t['role']
        row=dict(world=w,role=role,entry=t['entry'],terminal_frames=int(t['stable_controls']),complete=t['complete'])
        if not t['entry']:continue
        start=int(t['entry'])
        sample=[motion[role,w,k] for k in range(start,min(start+61,551))]
        def first(test):
            return next((int(s['k']) for s in sample if test(s)),'')
        row.update(first_speed_gt1=first(lambda s:float(s['speed_rad_s'])>1),
            first_foot_loss=first(lambda s:min(int(s['left']),int(s['right']))==0),
            first_head_contact=first(lambda s:int(s['head'])))
        for step in (0,5,10,15,20,25):
            for field in ['tilt_deg','speed_rad_s']:
                row[field+'_'+str(step)]=float(sample[step][field]) if step<len(sample) else ''
        rows.append(row)
save('handoff.csv',rows)
for r in rows:
    print(r['world'],r['role'],r['entry'],r['terminal_frames'],r['first_foot_loss'],r['first_head_contact'],
          [round(r['tilt_deg_'+str(i)],2) for i in [0,5,10,15,20,25]])
