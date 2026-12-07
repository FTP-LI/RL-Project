"""Screen the path from the measured folded neck toward standing HOME with the rest of the pose fixed."""
import argparse
import json
import mujoco
import numpy as np
from screen_getup_terminal_height_reserve import ROOT,checked,geometry,inspect,SelfContact,write_rows


def main(key):
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    f=checked(ROOT/n['collection'],n['collection_sha256'])
    col=json.loads(f.read_bytes());cfg=json.loads(checked(ROOT/n['protocol'],n['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    data=mujoco.MjData(model);role=cfg['standing_pair']['roles'][-1]
    ix=cfg['walking']['joint_names'].index('neck_pitch')
    addr=col['qpos_joint_addresses'][ix];end=cfg['switch_policies']['stand']['home'][ix]
    worlds=(176,223,404,428,677);rows=[]
    for k in (425,500,550):
        part=next(c for c in col['branches'][role]['chunks'] if c['first']<=k<=c['last'])
        with np.load(checked(f.parent/role/part['file'],part['sha256'])) as z:
            starts=z['qpos'][k-part['first'],list(worlds)]
        for w,start in zip(worlds,starts):
            q=start.astype(float);guard=SelfContact(model,data,q)
            base=inspect(model,data,q)
            angles=np.linspace(q[addr],end,int(np.ceil(abs(end-q[addr])/.02))+1)
            for angle in angles:
                q[addr]=angle;pose=inspect(model,data,q)
                extra=1000*np.maximum(guard.depths()-guard.initial,0).max()
                rows.append(dict(world=w,state=k,neck_angle_rad=angle,change_rad=angle-start[addr],
                    head_floor_mm=pose['head_floor_mm'],head_floor_change_mm=pose['head_floor_mm']-base['head_floor_mm'],
                    additional_self_penetration_mm=extra,margin_mm=pose['margin_mm']))
    write_rows(ROOT/'records/reports'/key.replace('_','-')/'neck-clearance-screen.csv',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');main(p.parse_args().stage)
