"""Match pre-upright supine frames and separate joint configuration from subsequent motion."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'records/reports/getup-35-transfer'
SCENES = (297,404,677)


def checked(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest, path
    return path


def save(name, rows):
    with (OUT/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_rebound']
    path=checked(ROOT/node['collection'],node['collection_sha256'])
    raw=json.loads(path.read_bytes())
    protocol=json.loads((path.parent/'protocol.json').read_bytes())
    joints=protocol['walking']['joint_names']
    matches=[]; motion=[]; routes=[]; counts=[]
    for role in ('original-first','original-repeat'):
        sub=path.parent/role;br=raw['branches'][role]
        part=br['chunks'][0]
        with np.load(checked(sub/part['file'],part['sha256'])) as z:
            q=z['quaternion'].astype(float)
            t=np.degrees(np.arccos(np.clip(1-2*(q[...,1]**2+q[...,2]**2),-1,1)))
            pos=z['joint_positions']; feet=z['foot_contact'];head=z['head_contact']
        part=br['chunks'][-1]
        with np.load(checked(sub/part['file'],part['sha256'])) as z:success=z['roll_phase'][-1]==1
        with np.load(sub/'release-poses.npz') as z:supine=z['poses']=='supine'
        with np.load(checked(sub/'pre-roll-standing.npz',br['standing_sha256'])) as z:target=z['actual_target']
        qw,qx,qy,qz=np.moveaxis(q,-1,0)
        body_up=np.stack([2*(qx*qz-qw*qy),2*(qy*qz+qw*qx),1-2*(qx*qx+qy*qy)],axis=-1)
        speed=np.full_like(t,np.nan);speed[2:]=(t[:-2]-t[2:])/.04
        contact=4*head+2*feet[:,:,0]+feet[:,:,1]
        neck=pos[:,:,joints.index('neck_pitch')]
        for w in SCENES:
            k=np.flatnonzero(t[:,w]<=35)[0]
            assert not success[w] and supine[w]
            diffs=[abs(t-t[k,w])/3,abs(speed-speed[k,w])/30,abs(neck-neck[k,w])/.15]
            mask=(np.maximum.reduce(diffs)<1)&(contact==contact[k,w])&supine&success
            initial=mask.any(0).sum()
            mask &= (np.minimum.accumulate(t,axis=0)>15)&(speed>0)
            mask[-15:]=False
            choices=np.flatnonzero(mask.any(0))
            counts.append(dict(role=role,scene=w,all_matches=initial,approaching=len(choices)))
            distance=sum(x*x for x in diffs)
            for w2 in choices:
                h=np.argmin(np.where(mask[:,w2],distance[:,w2],np.inf))
                matches.append(dict(role=role,scene=w,scene_ms=(k+1)*20,reference=w2,reference_ms=(h+1)*20,
                    tilt=t[k,w],reference_tilt=t[h,w2],speed=speed[k,w],reference_speed=speed[h,w2],
                    neck=neck[k,w],reference_neck=neck[h,w2],contact_bits=contact[k,w],up_axis_gap_deg=np.degrees(np.arccos(np.clip(body_up[k,w]@body_up[h,w2],-1,1)))))
                for step in (0,1,2,3,4,5,8,10,15):
                    routes.append(dict(role=role,scene=w,reference=w2,elapsed_ms=20*step,tilt=t[k+step,w],
                        reference_tilt=t[h+step,w2],contact=contact[k+step,w],reference_contact=contact[h+step,w2]))
                    for j,name in enumerate(joints):
                        if not any(x in name for x in ('hip','knee','ankle')):continue
                        motion.append(dict(role=role,scene=w,reference=w2,elapsed_ms=20*step,joint=name,
                            angle_gap_rad=float(pos[h+step,w2,j]-pos[k+step,w,j]),
                            movement_gap_rad=float((pos[h+step,w2,j]-pos[h,w2,j])-(pos[k+step,w,j]-pos[k,w,j])),
                            target_gap_rad=float(target[h+step,w2,j]-target[k+step,w,j])))
    for table,rows in [('matches',matches),('joint-motion',motion),('support',routes),('counts',counts)]:save(table+'.csv',rows)
    sensitivity=[]
    for limit in (5,10,180):
        for role,w in dict.fromkeys((r['role'],r['scene']) for r in matches):
            selected={r['reference'] for r in matches if r['role']==role and r['scene']==w and r['up_axis_gap_deg']<=limit}
            rows=[r for r in motion if r['role']==role and r['scene']==w and r['reference'] in selected and r['joint']=='right_hip_yaw']
            def median_at(ms,key):
                values=[r[key] for r in rows if r['elapsed_ms']==ms]
                return float(np.median(values)) if values else None
            sensitivity.append(dict(max_up_axis_gap_deg=limit,role=role,scene=w,n=len(selected),
                target_gap_at_entry=median_at(0,'target_gap_rad'),motion_gap_80ms=median_at(80,'movement_gap_rad')))
    save('orientation-check.csv',sensitivity)
    print(counts)


if __name__=='__main__':
    main()
