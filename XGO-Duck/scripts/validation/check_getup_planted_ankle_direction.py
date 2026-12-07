"""Measure the sign of an ankle correction if that foot were held flat at its current pose."""
import csv
import json
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from check_getup_neck_target_handoff import ROOT,checked,write_rows
from measure_getup_support_rotation import tilt_components
from measure_self_contact_physical import geometry,run_protocol
from test_getup_terminal_height_reserve import route


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_terminal_height_reserve']
    src=checked(ROOT/node['collection'],node['collection_sha256'])
    col=json.loads(src.read_bytes())
    cfg=run_protocol(src.parent,node,col)
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    data=mujoco.MjData(model)
    report=ROOT/'records/reports/getup-terminal-height-reserve'
    with (report/'before-height-rotation.csv').open() as f:
        rotations={(x['role'],int(x['world']),int(x['state'])):x for x in csv.DictReader(f)}
    rows=[]
    for role in ('zero-height-first','zero-height-repeat','eight-mm-terminal-height'):
        for part in col['branches'][role]['chunks']:
            if part['last']<230 or part['first']>278:continue
            folder=src.parent/role
            with np.load(checked(folder/part['file'],part['sha256'])) as z:
                qs=z['qpos'];states=z['control']
            for w in (223,428):
                with np.load(folder/'pivot-journal'/f'supported-rise-{w}.npz') as z:
                    ref=z['planned_qpos'][0,3:7]
                qw,qx,qy,qz=ref
                yaw=np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
                forward=np.array([np.cos(yaw),np.sin(yaw),0.])
                def angle(v):return np.degrees(np.arctan2(v@forward,v[2]))
                for i,state in enumerate(states):
                    record=rotations.get((role,w,state))
                    if not record or not 230<=state<=278:continue
                    q=qs[i,w]
                    for side in ('left','right'):
                        if int(record[side])==0:continue
                        jid=model.joint('robot/'+side+'_ankle').id
                        gid=model.geom('robot/'+side+'_foot_collision').id
                        data.qpos[:]=q;mujoco.mj_kinematics(model,data)
                        foot=data.geom_xmat[gid].reshape(3,3).copy()
                        up=tilt_components(q[None,3:7])[0]
                        data.qpos[model.jnt_qposadr[jid]]+=.01
                        mujoco.mj_kinematics(model,data)
                        delta=foot@data.geom_xmat[gid].reshape(3,3).T
                        response=angle(delta@up)-angle(up)
                        rows.append(dict(role=role,world=w,state=state,side=side,tilt_error_deg=float(record['fore_aft_deg'])-float(record['planned_fore_aft_deg']),delta_deg_for_plus_001_rad=response))
    write_rows(report/'planted-ankle-direction.csv',rows)
    for w in (223,428):
        for side in ('left','right'):
            vals=[r['delta_deg_for_plus_001_rad'] for r in rows if r['world']==w and r['side']==side]
            print(w,side,len(vals),min(vals),max(vals),flush=True)
if __name__=='__main__':main()
