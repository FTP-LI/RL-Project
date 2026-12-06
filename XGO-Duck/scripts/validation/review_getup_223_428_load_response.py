"""Recompute head unloading, renewed head support and pivot endpoints from physical samples."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/getup-223-428-load-response'


def checked(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest, path
    return path


def save(filename, rows):
    with (OUT/filename).open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def onset(mask, t, after):
    window=np.lib.stride_tricks.sliding_window_view(mask,10).all(1)
    ids=np.flatnonzero(window & (t[:len(window)]>=after))
    return int(t[ids[0]]) if len(ids) else None


def main():
    goals=json.loads((ROOT/'project.json').read_bytes())['goal_execution']
    node=goals['getup_223_428_load_response']
    collection=checked(ROOT/node['collection'],node['collection_sha256'])
    col=json.loads(collection.read_bytes())
    series=[];events=[]
    with np.load(checked(collection.parent/'getup-response.npz',col['entry_response_sha256'])) as z:
        assert list(z['load_channels'])==['ground','head','left_foot','right_foot']
        for role in col['branches']:
            active=z['role']==role
            k=z['control'][active]
            times=np.arange(2,1201,2)
            np.testing.assert_array_equal(k,np.repeat(np.arange(100,160),10))
            for i,world in enumerate(z['worlds']):
                simulator=z['time'][active,i];np.testing.assert_allclose(np.diff(simulator),.002,atol=1e-6)
                q=z['qpos'][active,i];load=z['load_bw'][active,i];vel=z['qvel'][active,i]
                target=z['target'][active,i];torque=z['torque'][active,i]
                tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
                joint='head_pitch' if world==223 else 'head_yaw'
                j=list(z['joint_names']).index(joint);a=col['qpos_joint_addresses'][j]
                assert q.shape[1]==21 and vel.shape[1]==20 and a==7+j
                head_off=onset(load[:,1]<=.05,times,300)
                assert head_off is not None
                head_back=onset(load[:,1]>=.1,times,head_off+20)
                both=onset(np.min(load[:,2:4],axis=1)>=.1,times,300)
                events.append(dict(role=role,world=world,head_unload_ms=head_off,
                    head_reloaded_ms=head_back,both_loaded_ms=both,final_tilt_deg=tilt[-1],
                    final_100ms_mean_head_bw=load[-50:,1].mean()))
                for n,t in enumerate(times):
                    series.append(dict(role=role,world=world,ms=t,head_bw=load[n,1],
                        left_bw=load[n,2],right_bw=load[n,3],tilt_deg=tilt[n],height_mm=q[n,2]*1000,
                        joint=joint,target_rad=target[n,j],measured_rad=q[n,a],torque_nm=torque[n,j],
                        joint_velocity_rad_s=vel[n,a-1]))
    save('release-series.csv',series);save('support-events.csv',events)
    for row in events:print(row)
    node=goals['neck_contact_full_route'];p=checked(ROOT/node['collection'],node['collection_sha256'])
    col=json.loads(p.read_bytes());rows=[]
    for role,branch in col['branches'].items():
        journal=p.parent/role/'pivot-journal'/'pivot-control.json'
        selected=json.loads(checked(journal,branch['pivot_sha256']).read_bytes())['selection']
        for c in branch['chunks']:
            steps=[k for k in (175,275,300,325) if c['first']<=k<=c['last']]
            if not steps:continue
            with np.load(checked(p.parent/role/c['file'],c['sha256'])) as z:
                for k in steps:
                    n=np.flatnonzero(z['control']==k).item()
                    for world in [223,428]:
                        item=next(x for x in selected if x['scene']==world)
                        q=z['qpos'][n,world]
                        tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))
                        rows.append(dict(role=role,world=world,control=k,pivot_eligible=int(item['eligible']),
                            height_mm=q[2]*1000,tilt_deg=tilt,head=int(z['head_contact'][n,world]),
                            feet=int(z['original_feet'][n,world].sum())))
    save('full-route-pivot.csv',rows)


if __name__=='__main__':
    main()
