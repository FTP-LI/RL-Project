"""Reconstruct head mesh clearance and neck leverage before opposite same-scene contacts."""
import csv
import numpy as np
import mujoco
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from review_roll_landing_net_progress import read_window
from test_roll_entry_knee_pulse import KEY,ROLES,REPORT,route


def main():
    node=route.read(route.PROJECT)['goal_execution'][KEY];src=route.ROOT/node['collection']
    raw=route.read(src,node['collection_sha256']);folder=src.parent
    cfg=route.read(folder/'protocol.json')
    with (REPORT/'same-scene-decomposition.csv').open() as f:
        cases=[r for r in csv.DictReader(f) if r['retained_surface']=='head']
    worlds=[int(x['world']) for x in cases]
    model=Scene(configured(cfg).scene,device='cpu').compile();plant=mujoco.MjData(model)
    g=model.geom('robot/head_collision').id;mesh=model.geom_dataid[g]
    v=model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh]+model.mesh_vertnum[mesh]].copy()
    i=cfg['walking']['joint_names'].index('neck_pitch');addr=raw['qpos_joint_addresses'][i]
    low,high=cfg['environment']['joint_limits'][i]
    def height(q):
        plant.qpos[:]=q;mujoco.mj_kinematics(model,plant)
        return float((v@plant.geom_xmat[g].reshape(3,3)[2,:]+plant.geom_xpos[g,2]).min()*1000)
    rows=[]
    controls=[int(r['critical_ms'])//20+600 for r in cases]
    first=min(controls)-5;last=max(controls)
    for role in ROLES[:2]:
        tr=read_window(folder,dict(prefix=raw['prefix'],role=role,branch=raw['branches'][role]),worlds,first,last,
                       ('qpos','ground_contact','head_contact'))
        for idx,(case,k) in enumerate(zip(cases,controls)):
            for offset in (-80,-60,-40,-20,0):
                j=k-first+offset//20;q=tr['qpos'][j,idx].astype(float)
                h=height(q);before=height(tr['qpos'][j-1,idx])
                altered=q.copy();altered[addr]=np.clip(q[addr]+.02,low,high)
                rows.append(dict(world=worlds[idx],role=role,outcome='landed' if role==case['success_repeat'] else 'missed',
                    event_ms=(k-600)*20,offset_ms=offset,head_clearance_mm=h,head_mean_vertical_mm_s=(h-before)/.02,
                    neck_angle_rad=q[addr],static_neck_plus_002_mm=height(altered)-h,
                    head_contact=int(tr['head_contact'][j,idx]),ground_contact=int(tr['ground_contact'][j,idx])))
    with (REPORT/'head-approach.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print('Head approach pairs',len(worlds),'frames',len(rows),flush=True)

if __name__=='__main__':main()
