"""Construct a geometrically checkable 12-control transition between the two already measured end poses."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation,Slerp
from screen_getup_terminal_height_reserve import ROOT,checked,write_rows,geometry,inspect,balance
import json


def terminal_transition(path,goal,progress=12):
    count=335-175
    assert len(path)<=count
    start=path[-1];f=np.arange(1,progress+1)/progress
    q=start[None,:]+(goal-start)[None,:]*f[:,None]
    rotations=Rotation.from_quat(np.roll(np.stack([start[3:7],goal[3:7]]),-1,axis=1))
    q[:,3:7]=np.roll(Slerp([0.,1.],rotations)(f).as_quat(),1,axis=1)
    return np.vstack([path,np.repeat(start[None,:],count-len(path),axis=0),q])


def main():
    key='getup_terminal_tilt';n=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    f=checked(ROOT/n['collection'],n['collection_sha256']);col=json.loads(f.read_bytes())
    cfg=json.loads(checked(ROOT/n['protocol'],n['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();d=mujoco.MjData(model)
    records=json.loads(checked(f.parent/'supported-selection.json',col['support_selection_sha256']).read_bytes())
    groups=cfg['standing_pair']['roles'];reference,candidate=groups[1],groups[-1]
    worlds=[r['world'] for r in records if r['role']==reference and r['activated']]
    rows=[]
    for w in worlds:
        def read(role):
            with np.load(f.parent/role/'pivot-journal'/f'supported-rise-{w}.npz') as z:return z['planned_qpos']
        x,y=read(reference),read(candidate);trajectory=terminal_transition(x,y[-1])
        for i,q in enumerate(trajectory[-12:]):
            pose=inspect(model,d,q);load=balance(model,d,q,.8)
            rows.append(dict(world=w,control=335+i,tilt_deg=pose['tilt_deg'],height_mm=pose['height_mm'],
                margin_mm=pose['margin_mm'],feet_only_static=bool(load['feasible']),peak_motor_fraction=load['peak_fraction'],
                max_joint_delta_rad=np.max(abs(q[7:]-trajectory[-13+i,7:]))))
    out=ROOT/'records/reports/getup-settled-target';out.mkdir(exist_ok=True);write_rows(out/'transition.csv',rows)
    print(len(rows),'samples, feasible',sum(r['feet_only_static'] for r in rows),'maximum step',max(r['max_joint_delta_rad'] for r in rows))
if __name__=='__main__':main()
