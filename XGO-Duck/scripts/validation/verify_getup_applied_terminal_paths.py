"""Check the geometry of the actual final command path after retiming and extension."""
import argparse
import numpy as np
import mujoco
from review_getup_self_contact_physical import run_protocol,route
from measure_self_contact_physical import geometry
from check_getup_waypoint_segments import inspect
from check_getup_stance_torque import balance
from check_getup_neck_target_handoff import write_rows

def main(stage):
    n=route.read(route.PROJECT)['goal_execution'][stage];src=route.ROOT/n['collection']
    c=route.read(src,n['collection_sha256']);cfg=run_protocol(src.parent,n,c)
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    data=mujoco.MjData(model);rows=[]
    for row in route.read(src.parent/'supported-selection.json',c['support_selection_sha256']):
        if not row['activated']:continue
        p=src.parent/row['role']/'pivot-journal'/f"supported-rise-{row['world']}.npz"
        with np.load(p) as z:path=z['planned_qpos']
        obs=inspect(model,data,path[-1]);force=balance(model,data,path[-1],.8)
        rows.append(dict(role=row['role'],world=row['world'],last_control=175+len(path)-1,sha256=route.sha(p),
            final_tilt_deg=obs['tilt_deg'],final_height_mm=obs['height_mm'],final_support_margin_mm=obs['margin_mm'],
            feet_only_static=force['feasible'],peak_motor_fraction=force['peak_fraction']))
    write_rows(route.ROOT/'records/reports'/stage.replace('_','-')/'applied-path-endpoints.csv',rows)
    for r in rows:
        if r['world'] in (223,428):print(r['role'],r['world'],r['final_tilt_deg'],r['final_height_mm'],r['feet_only_static'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');main(p.parse_args().stage)
