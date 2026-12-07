"""Align actuator targets, measured neck angles, and contact flags while changing get-up controllers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]

def checked(path,digest):
    with path.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==digest,path
    return path

def write_rows(path,rows):
    with path.open('w',encoding='utf8',newline='') as output:
        table=csv.DictWriter(output,fieldnames=rows[0])
        table.writeheader()
        table.writerows(rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',default='getup_self_contact_physical')
    parser.add_argument('--out',default='records/reports/getup-neck-target-handoff')
    args=parser.parse_args()
    project=json.loads((ROOT/'project.json').read_bytes())
    node=project['goal_execution'][args.stage]
    collection=checked(ROOT/node['collection'],node['collection_sha256'])
    run=json.loads(collection.read_bytes());folder=collection.parent
    protocol=checked(ROOT/node['protocol'],run['protocol_sha256'])
    assert protocol.read_bytes().replace(b'\r\n',b'\n')==(folder/'protocol.json').read_bytes().replace(b'\r\n',b'\n')
    cfg=json.loads(protocol.read_bytes());names=cfg['walking']['joint_names'];neck=names.index('neck_pitch')
    bounds=np.array(cfg['walking']['joint_limits']);low=bounds[neck,0]
    receipts=json.loads(checked(folder/'supported-receipts.json',run['support_receipts_sha256']).read_bytes())
    receipts={(r['role'],r['world'],r['control']):r['target_rad'] for r in receipts}
    rows=[];totals=[]
    for role,br in run['branches'].items():
        p=checked(folder/role/'pre-roll-standing.npz',br['standing_sha256'])
        with np.load(p) as z:targets=z['actual_target']
        current={}
        for part in br['chunks']:
            if part['first']>351:break
            with np.load(checked(folder/role/part['file'],part['sha256'])) as z:
                sliced={key:z[key][:,[223,428]] for key in ('qpos','qvel','head_contact','original_feet')}
                for i,k in enumerate(z['control']):
                    if 176<=k<=351:
                        for j,w in enumerate((223,428)):
                            current[int(k),w]=tuple(sliced[key][i,j] for key in ('qpos','qvel','head_contact','original_feet'))
        for w in (223,428):
            planfile=folder/role/'pivot-journal'/f'supported-rise-{w}.npz'
            plan=None
            if planfile.exists():
                with np.load(planfile) as z:plan=z['planned_qpos']
            part=[]
            for k in range(175,351):
                q,v,head,feet=current[k+1,w]
                sent=targets[k-100,w]
                if (role,w,k) in receipts:np.testing.assert_allclose(receipts[role,w,k],sent,atol=3e-5,rtol=0)
                r=dict(role=role,world=w,control=k,state_after=k+1,path_received=int((role,w,k) in receipts),
                    requested_neck_rad=float(sent[neck]),joint_lower_rad=low,neck_actual_rad=float(q[7+neck]),
                    neck_velocity_rad_s=float(v[6+neck]),neck_outside_by_rad=max(0.,low-float(sent[neck])),
                    other_target_overruns=int(np.count_nonzero(np.delete(np.maximum(bounds[:,0]-sent,sent-bounds[:,1]),neck)>.001)),
                    planned_neck_rad='',planned_peak_body_joint_delta_rad='',actual_height_mm=1000*float(q[2]),
                    actual_tilt_deg=np.rad2deg(np.arccos(np.clip(1-2*(float(q[4])**2+float(q[5])**2),-1,1))),
                    head_contact=int(head),left_foot=int(feet[0]),right_foot=int(feet[1]))
                if plan is not None:
                    pose=plan[min(k-175,len(plan)-1)]
                    r['planned_neck_rad']=pose[7+neck]
                    r['planned_peak_body_joint_delta_rad']=float(np.max(abs(np.delete(pose[7:]-plan[0,7:],neck))))
                rows.append(r);part.append(r)
            cross=next((r for r in part if r['neck_outside_by_rad']<=.001),None)
            feet_only=next((r for r in part if not r['head_contact'] and r['left_foot'] and r['right_foot']),None)
            totals.append(dict(role=role,world=w,applied=sum(r['path_received'] for r in part),
                start_neck_overrun_rad=part[0]['neck_outside_by_rad'],first_in_range_control=cross['control'] if cross else '',
                initial_outside_ms=(cross['control']-175)*20 if cross else '',actual_at_reentry=cross['neck_actual_rad'] if cross else '',
                planned_other_joint_motion_at_reentry=cross['planned_peak_body_joint_delta_rad'] if cross else '',
                first_feet_only_state=feet_only['state_after'] if feet_only else '',
                worst_other_target_count=max(r['other_target_overruns'] for r in part)))
    out=ROOT/args.out;out.mkdir(parents=True,exist_ok=True)
    write_rows(out/'neck-by-control.csv',rows);write_rows(out/'neck-handoff-summary.csv',totals)
    print(totals[-2:])

if __name__=='__main__':main()
