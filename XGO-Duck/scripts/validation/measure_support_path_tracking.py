"""Compare desired and measured poses at the same time; never impose a planned base motion."""
import csv
import numpy as np
from test_getup_support_path import route,ROLES,KEY,REPORT
from review_roll_landing_net_progress import read_window


def main():
    node=route.read(route.PROJECT)['goal_execution'][KEY];src=route.ROOT/node['collection']
    col=route.read(src,node['collection_sha256']);folder=src.parent
    role=ROLES[-1];br=col['branches'][role]
    selection=route.read(folder/'supported-selection.json',col['support_selection_sha256'])
    worlds=sorted(x['world'] for x in selection if x['activated'])
    doses=route.read(folder/'supported-receipts.json',col['support_receipts_sha256'])
    dose={(r['world'],r['control']):np.array(r['target_rad']) for r in doses}
    cfg=route.read(folder/'protocol.json',col['protocol_sha256']);names=cfg['walking']['joint_names']
    ids=col['qpos_joint_addresses'];tr=read_window(folder,dict(prefix=col['prefix'],branch=br,role=role),worlds,175,550,
        ('qpos','head_contact','original_feet','angular_velocity'))
    def angle(q):return float(np.rad2deg(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1))))
    rows=[]
    for i,w in enumerate(worlds):
        file=folder/role/'pivot-journal'/f'supported-rise-{w}.npz'
        with np.load(file) as z:path=z['planned_qpos']
        assert len(path)-1==next(x['controls'] for x in selection if x['world']==w)
        for k in range(175,550):
            if (w,k) not in dose:continue
            expected=path[min(k-175,len(path)-1)];measured=tr['qpos'][k+1-175,i]
            error=dose[w,k]-measured[ids];j=int(np.argmax(np.abs(error)))
            rows.append(dict(world=w,control=k,state_after=k+1,path_last_control=175+len(path)-1,
                target_height_mm=expected[2]*1000,measured_height_mm=measured[2]*1000,
                planned_tilt_deg=angle(expected),measured_tilt_deg=angle(measured),
                feet=int(tr['original_feet'][k+1-175,i].sum()),head=int(tr['head_contact'][k+1-175,i]),
                angular_speed=float(np.linalg.norm(tr['angular_velocity'][k+1-175,i])),peak_joint=names[j],target_minus_measured_rad=float(error[j])))
    if rows:
        with (REPORT/'tracking.csv').open('w',newline='') as f:
            out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
        for r in rows:
            if r['control']==r['path_last_control']:print(r)
    print('Tracked scenes',worlds)


if __name__=='__main__':main()
