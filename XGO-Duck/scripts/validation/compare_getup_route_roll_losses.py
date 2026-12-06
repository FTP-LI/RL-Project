"""Match a support-angle miss to a successful roll of the same release posture at the roll entrance."""
import csv
import json
import numpy as np
from check_getup_35_transfer import ROOT,checked
from review_roll_landing_net_progress import read_window
from roll_metrics import progress
from verify_getup_rebound import save

OUT=ROOT/'records/reports/getup-guidance-full-route'


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_guidance_full_route']
    path=checked(ROOT/node['collection'],node['collection_sha256'])
    raw=json.loads(path.read_bytes());folder=path.parent;plan=json.loads((folder/'protocol.json').read_bytes())
    with (OUT/'upstream-scenes.csv').open() as f:lost=list(csv.DictReader(f))
    with (OUT/'command-losses.csv').open() as f:counts=list(csv.DictReader(f))
    with np.load(checked(folder/'release-poses.npz',raw['release_sha256'])) as z:actual=z['poses']
    start=plan['composition']['roll_start_control'];end=plan['composition']['roll_deadline_control']
    rows=[];samples=[];all_ids=np.arange(len(actual))
    for role,branch in raw['branches'].items():
        run=dict(prefix=raw['prefix'],role=role,branch=branch)
        c={r['command']:int(r['admitted'])-int(r['required']) for r in counts if r['role']==role}
        misses=[r for r in lost if r['role']==role and r['first_failed_gate']=='insufficient-ground-supported-rotation' and c[r['command']]<=0]
        admitted=set(branch['command_entry_worlds'])
        access=read_window(folder,run,all_ids,start,start,('qpos','qvel'))
        q=access['qpos'][0];vel=access['qvel'][0]
        for r in misses:
            w=int(r['scene'])
            group=plan['seven_command']['groups'][r['command']]
            pool=np.array(sorted(i for i in admitted.intersection(group) if actual[i]==actual[w]))
            if not len(pool):continue
            # Joint angles, root height, root tilt and root angular speed describe the roll entry independent of planar location.
            g=lambda x:np.stack([2*(x[:,1]*x[:,3]-x[:,0]*x[:,2]),2*(x[:,2]*x[:,3]+x[:,0]*x[:,1]),1-2*(x[:,1]**2+x[:,2]**2)],axis=1)
            gravity=g(q[:,3:7]);score=((q[pool,2]-q[w,2])/.01)**2
            score+=np.mean(((q[pool,7:]-q[w,7:])/.1)**2,axis=1)+np.mean(((gravity[pool]-gravity[w])/.1)**2,axis=1)
            score+=np.mean(((vel[pool,3:6]-vel[w,3:6])/1.)**2,axis=1)
            ref=int(pool[np.argmin(score)])
            tr=read_window(folder,run,[w,ref],start,end,('quaternion','ground_contact','head_contact','original_feet','roll_phase'))
            geom,credited,_=progress(tr);geom=np.degrees(geom);credited=np.degrees(credited)
            # Stop the comparison when either roll exits its active phase; later standing rotations do not earn score.
            active=(tr['roll_phase']==1).all(1)
            limit=next((j for j,flag in enumerate(active[1:],1) if not flag),len(active))
            peak=np.argmax(credited[:limit],axis=0)
            a=int(peak[0]);at=np.flatnonzero((credited[:limit,1]-credited[:limit,0])>=3)
            first=int(at[0]) if len(at) else None
            rows.append(dict(role=role,command=r['command'],miss=w,matched=ref,pose=actual[w],
                match_cost=float(score.min()),official_peak_deg=r['peak_supported_deg'],common_active_ms=(limit-1)*20,
                comparison_peak_miss_deg=credited[a,0],comparison_peak_ref_deg=credited[peak[1],1],
                first_ref_lead_3deg_ms='' if first is None else first*20,
                first_lead_miss_ground='' if first is None else int(tr['ground_contact'][first,0]),
                first_lead_ref_ground='' if first is None else int(tr['ground_contact'][first,1]),
                largest_forward_airborne_miss_deg=np.maximum(0,np.diff(geom[:limit,0])-np.diff(credited[:limit,0])).max(initial=0),
                largest_forward_airborne_ref_deg=np.maximum(0,np.diff(geom[:limit,1])-np.diff(credited[:limit,1])).max(initial=0)))
            for i in range(limit):
                samples.append(dict(role=role,miss=w,matched=ref,ms=i*20,miss_geom=geom[i,0],ref_geom=geom[i,1],
                    miss_supported=credited[i,0],ref_supported=credited[i,1],miss_ground=int(tr['ground_contact'][i,0]),
                    ref_ground=int(tr['ground_contact'][i,1]),miss_head=int(tr['head_contact'][i,0]),ref_head=int(tr['head_contact'][i,1])))
    if rows:
        save(OUT,'roll-loss-pairs.csv',rows);save(OUT,'roll-loss-series.csv',samples)
    print(len(rows),'pairs',flush=True)


if __name__=='__main__':main()
