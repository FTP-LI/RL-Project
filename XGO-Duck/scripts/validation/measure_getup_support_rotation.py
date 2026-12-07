"""Pair the delivered path with the following physical state, in terrain-fixed tilt coordinates."""
import csv
import json
from pathlib import Path

import numpy as np

from check_getup_neck_target_handoff import ROOT, checked, write_rows


def tilt_components(q):
    # Horizontal components of the trunk's upward axis in its initial yaw frame.
    w,x,y,z=q.T
    return np.stack((2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)),axis=1)


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_terminal_height_reserve']
    path=checked(ROOT/node['collection'],node['collection_sha256'])
    data=json.loads(path.read_bytes())
    out=ROOT/'records/reports/getup-terminal-height-reserve'
    with (out/'first-actual-height-change.csv').open() as f:
        limits={int(r['world']):int(r['first_sent_change']) for r in csv.DictReader(f)}
    roles=('zero-height-first','zero-height-repeat','eight-mm-terminal-height')
    rows=[]
    for role in roles:
        directory=path.parent/role
        fields={key:[] for key in ('control','qpos','original_feet','head_contact')}
        worlds=sorted(limits)
        for part in data['branches'][role]['chunks']:
            if part['last']<175 or part['first']>max(limits.values()):continue
            with np.load(checked(directory/part['file'],part['sha256'])) as trace:
                for key in fields:
                    fields[key].append(trace[key] if key=='control' else trace[key][:,worlds])
        states,actual,feet,head=(np.concatenate(v) for v in fields.values())
        for j,world in enumerate(worlds):
            with np.load(directory/'pivot-journal'/f'supported-rise-{world}.npz') as src:
                planned=src['planned_qpos']
            mask=(states>=176)&(states<=limits[world])
            times=states[mask]
            q=actual[mask,j]
            target=planned[np.minimum(times-1-175,len(planned)-1)]
            qw,qx,qy,qz=planned[0,3:7]
            yaw=np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
            rot=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
            def angles(arr):
                up=tilt_components(arr[:,3:7])
                return np.rad2deg(np.arctan2(up[:,:2]@rot,up[:,2:3]))
            real,plan=angles(q),angles(target)
            for i,state in enumerate(times):
                rows.append(dict(role=role,world=world,state=state,control=state-1,fore_aft_deg=real[i,0],
                    planned_fore_aft_deg=plan[i,0],lateral_deg=real[i,1],planned_lateral_deg=plan[i,1],
                    left=int(feet[mask,j,0][i]),right=int(feet[mask,j,1][i]),head=int(head[mask,j][i])))
    write_rows(out/'before-height-rotation.csv',rows)
    for role in roles:
        print(role,[(r['state'],*[round(r[k],1) for k in ('fore_aft_deg','planned_fore_aft_deg','lateral_deg','planned_lateral_deg')]) for r in rows
            if r['world']==428 and r['role']==role and r['state'] in (230,240,250,260,270,278)])
if __name__=='__main__':main()
