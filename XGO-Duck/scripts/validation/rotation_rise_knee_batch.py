"""Align the 401st control, as well as the true transfer tick, without shifting the scoring window."""
from pathlib import Path
import json,csv,sys,io
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-knee-batch'
local=out.parent/'rise-knee-phase'
def rows(f):
    with f.open() as fp:return list(csv.DictReader(fp))
def check(f,data):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
    if '--write' in sys.argv:f.write_bytes(buf.getvalue().encode())
    assert f.read_bytes()==buf.getvalue().encode()
motion={(r['role'],int(r['world']),int(r['k'])):r for r in rows(out/'motion.csv')}
loads={(r['role'],int(r['world']),int(r['k'])):r for r in rows(out/'loads.csv')}
old={(r['arm'],int(r['tag']),int(r['k'])):r for r in rows(local/'motion.csv')}
meta=json.loads((local/'receipt.json').read_bytes())
records=[];summary=[]
for w in (297,677,439,465):
    snap=meta['snapshots'][str(w)]
    with np.load(local/f'{w}.npz') as z:
        for phase,r in [('local',r) for r in snap['order']]+[('batch',r) for r in ('selected-first','selected-repeat','phase-a','phase-b')]:
            sample=[]
            for k in range(365,411):
                if phase=='local':
                    row=old[r,w,k]
                    v=z['v'][snap['order'].index(r),k-snap['clock'],3:6].astype(float)
                    left,right=float(row['left']),float(row['right'])
                    entry=int(row['entry']);speed=float(row['speed'])
                    tilt=float(row['tilt'])
                else:
                    row=loads[r,w,k];m=motion[r,w,k]
                    v=np.array([float(row['body_'+axis]) for axis in 'xyz'])
                    left,right=float(row['left_bw']),float(row['right_bw'])
                    entry=int(row['entry']) if row['entry'] else None
                    speed=float(m['speed_rad_s']);tilt=float(m['tilt_deg'])
                    assert abs(float(row['body_speed'])-speed)<1e-5
                assert np.isfinite(v).all() and abs(np.linalg.norm(v)-speed)<2e-5
                sample.append(dict(world=w,branch=phase,role=r,k=k,entry=entry,age=k-entry if entry else '',
                    left_bw=left,right_bw=right,tilt_deg=tilt,wx=v[0],wy=v[1],wz=v[2],speed=speed,
                    horizontal=float(np.linalg.norm(v[:2])),speed_ok=int(speed<=1)))
            records.extend(sample)
            first=sample[401-365]
            # Compare like windows only. Short returns below threshold are not full hold scores.
            before=sample[:401-365+1]
            last=next((u['k'] for u in reversed(before) if not u['speed_ok']),None)
            end=next((u['k'] for u in sample if u['k']>=401 and u['speed_ok']),None)
            summary.append(dict(**first,last_over_in_365_401=last,first_within_in_401_410=end))
check(out/'rotation.csv',records);check(out/'step401.csv',summary)
print('Verified',len(records),'three-axis speeds, loads and',len(summary),'matched step-401 records')
