"""Compare stationary getup endpoints with passing stand entries of the same landed posture."""
import argparse
import csv
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows

def main(key):
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    path=checked(ROOT/node['collection'],node['collection_sha256'])
    col=json.loads(path.read_bytes());cfg=json.loads(checked(ROOT/node['protocol'],node['protocol_sha256']).read_bytes())
    out=ROOT/'records/reports'/key.replace('_','-')
    with (out/'world-results.csv').open() as f:results=list(csv.DictReader(f))
    rows=[];summary=[]
    for role in cfg['standing_pair']['roles'][1:]:
        br=col['branches'][role];d=path.parent/role
        outcomes=sorted((r for r in results if r['role']==role),key=lambda r:int(r['world']))
        passed=np.array([r['complete']=='1' for r in outcomes]);pose=np.array([r['actual'] for r in outcomes])
        chunk=next(c for c in br['chunks'] if c['first']<=550<=c['last'])
        with np.load(checked(d/chunk['file'],chunk['sha256'])) as f:
            joints=f['qpos'][550-chunk['first']][:,col['qpos_joint_addresses']]
        with np.load(checked(d/'pre-roll-standing.npz',br['standing_sha256'])) as f:
            sent=f['actual_target'][449]
            mode=f['mode'][450]
            if f['raw'].shape[-1]!=joints.shape[-1]:raise ValueError('Wrong action index')
            incoming=np.clip(f['raw'][450]+np.array(cfg['switch_policies']['stand']['home']),*np.array(cfg['environment']['joint_limits']).T)
        for w in (176,223,404,428,677):
            ids=np.flatnonzero(passed & (pose==pose[w]) & (mode==1))
            ids=ids[ids!=w];assert len(ids)>=20
            distance=np.sqrt(np.mean((joints[ids]-joints[w])**2,axis=1))
            ref=int(ids[np.argmin(distance)]);names=cfg['walking']['joint_names']
            summary.append(dict(role=role,world=w,actual_pose=pose[w],success_pool=len(ids),closest_world=ref,
                closest_joint_rms_rad=distance.min(),in_stand=int(mode[w]==1)))
            for i,name in enumerate(names):
                pool=joints[ids,i];low,high=np.quantile(pool,[.05,.95])
                rows.append(dict(role=role,world=w,joint=name,angle_rad=joints[w,i],goal_rad=sent[w,i],
                    reference_world=ref,reference_angle_rad=joints[ref,i],reference_pool_low_rad=low,reference_pool_high_rad=high,
                    distance_outside_middle_90_rad=max(low-joints[w,i],joints[w,i]-high,0.),
                    incoming_stand_goal_rad=incoming[w,i] if mode[w]==1 else '',
                    incoming_minus_previous_rad=incoming[w,i]-sent[w,i] if mode[w]==1 else ''))
    write_rows(out/'same-pose-entry-reference.csv',summary)
    write_rows(out/'same-pose-entry-joints.csv',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');main(p.parse_args().stage)
