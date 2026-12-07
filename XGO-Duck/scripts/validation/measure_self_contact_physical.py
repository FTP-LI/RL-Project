"""Compare the planned joint path and measured response on the same physical clock."""
import csv
import mujoco
import numpy as np
from review_getup_self_contact_physical import run_protocol
from test_getup_self_contact_physical import route, KEY, REPORT, ROLES, START
from plan_getup_collision_aware import SelfContact, geometry
from check_getup_waypoint_segments import inspect
from review_roll_landing_net_progress import read_window


def main():
    node = route.read(route.PROJECT)['goal_execution'][KEY]
    src = route.ROOT / node['collection']
    col = route.read(src, node['collection_sha256'])
    folder = src.parent
    cfg = run_protocol(folder,node,col)
    selected = route.read(folder/'supported-selection.json', col['support_selection_sha256'])
    receipts = route.read(folder/'supported-receipts.json', col['support_receipts_sha256'])
    target = {(r['role'], r['control'], r['world']): np.array(r['target_rad']) for r in receipts}
    model = geometry.Scene(geometry.configured(cfg).scene, device='cpu').compile()
    sim = mujoco.MjData(model)
    names = cfg['walking']['joint_names']
    ids = col['qpos_joint_addresses']
    worlds = sorted({r['world'] for r in selected if r['activated']})
    results = []
    for role in ROLES:
        run = dict(prefix=col['prefix'], role=role, branch=col['branches'][role])
        tr = read_window(folder, run, worlds, START, 550, ('qpos','head_contact','original_feet'))
        for i,w in enumerate(worlds):
            paths = folder/role/'pivot-journal'/f'supported-rise-{w}.npz'
            path = None
            if paths.exists():
                with np.load(paths) as z:path = z['planned_qpos']
            guard = SelfContact(model, sim, tr['qpos'][0,i])
            for k in range(START,550):
                j = k+1-START
                q = tr['qpos'][j,i]
                pose = inspect(model,sim,q)
                row = dict(role=role,world=w,control=k,state_after=k+1,
                    actual_height_mm=pose['height_mm'],actual_tilt_deg=pose['tilt_deg'],
                    actual_head_floor_mm=pose['head_floor_mm'],actual_left_floor_mm=pose['left_floor_mm'],
                    actual_right_floor_mm=pose['right_floor_mm'],actual_self_mm=1000*guard.depths().max(),head_contact=int(tr['head_contact'][j,i]),
                    feet=int(tr['original_feet'][j,i].sum()),path_last='',planned_height_mm='',planned_tilt_deg='',
                    planned_head_floor_mm='',planned_self_mm='',worst_joint='',worst_error_rad='',head_pitch_error_rad='')
                if path is not None:
                    row['path_last'] = START+len(path)-1
                    planned = inspect(model,sim,path[min(k-START,len(path)-1)])
                    row.update(planned_height_mm=planned['height_mm'],planned_tilt_deg=planned['tilt_deg'],
                               planned_self_mm=1000*guard.depths().max(),planned_head_floor_mm=planned['head_floor_mm'])
                if (role,k,w) in target:
                    diff = target[role,k,w]-q[ids]
                    largest = int(np.argmax(np.abs(diff)))
                    row.update(worst_joint=names[largest],worst_error_rad=diff[largest])
                    for h,name in enumerate(names):
                        if name.endswith('head_pitch'):row['head_pitch_error_rad']=diff[h]
                results.append(row)
    with (REPORT/'tracking.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0]);writer.writeheader();writer.writerows(results)
    print('Measured scenes:',worlds,'rows:',len(results))


if __name__=='__main__':main()
