"""Check a one-joint path toward standing neck HOME on the common eight-degree planned posture."""
import argparse
import json
import numpy as np
import mujoco
from screen_getup_terminal_height_reserve import ROOT,checked,geometry,SelfContact,inspect,balance,write_rows


def main(key):
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    f=checked(ROOT/n['collection'],n['collection_sha256']);col=json.loads(f.read_bytes())
    cfg=json.loads(checked(ROOT/n['protocol'],n['protocol_sha256']).read_bytes())
    role=cfg['standing_pair']['roles'][-1]
    selection=json.loads(checked(f.parent/'supported-selection.json',col['support_selection_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    data=mujoco.MjData(model)
    j=cfg['walking']['joint_names'].index('neck_pitch')
    addr=col['qpos_joint_addresses'][j];end=cfg['switch_policies']['stand']['home'][j]
    rows=[]
    for scene in selection:
        if scene['role']!=role or not scene['activated']:continue
        w=scene['world']
        with np.load(f.parent/role/'pivot-journal'/f'supported-rise-{w}.npz') as z:q=z['planned_qpos'][-1].copy()
        start=q[addr];guard=SelfContact(model,data,q)
        for k,angle in enumerate(np.linspace(start,end,int(np.ceil(abs(end-start)/.04))+1)):
            q[addr]=angle;pose=inspect(model,data,q);extra=1000*np.maximum(guard.depths()-guard.initial,0).max()
            load=balance(model,data,q,.8)
            rows.append(dict(world=w,offset=k,change_rad=angle-start,neck_rad=angle,head_floor_mm=pose['head_floor_mm'],
                support_margin_mm=pose['margin_mm'],extra_self_overlap_mm=extra,static_ok=int(load['feasible']),torque_fraction=load['peak_fraction']))
    write_rows(ROOT/'records/reports'/key.replace('_','-')/'planned-neck-return.csv',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');main(p.parse_args().stage)
