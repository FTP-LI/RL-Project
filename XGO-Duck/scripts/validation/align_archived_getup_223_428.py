"""Check full timed and terminal holds for archived left-group get-ups and compare their progression."""
import csv
import numpy as np
from verify_getup_anchor_same_release import independent_holds
from review_roll_landing_net_progress import read_window
from analyze_midroll_neck_response import write_csv
from test_roll_neck_pulse_timing import dev,REPORT

WORLDS=(223,428)
# One earlier matched experiment contains physical recoveries of both scenes.
# Keep both unmodified repetitions to expose the variability of this comparison.
RUNS={'getup_neck_limit_matched_trial':('distributed-reference','distributed-repeat'),
      'neck_contact_full_route':('selected-first','selected-repeat')}

def main():
    goals=dev.read(dev.PROJECT)['goal_execution'];summ=[];series=[];joint_rows=[];initial=None
    for stage,roles in RUNS.items():
        node=goals[stage];src=dev.ROOT/node['collection'];raw=dev.read(src,node['collection_sha256']);folder=src.parent
        p=dev.read(dev.ROOT/node['protocol'],node['protocol_sha256']);criteria=p['environment']['criteria']
        with np.load(folder/'initial.npz') as z:q0=z['qpos'][list(WORLDS)]
        if initial is None:initial=q0
        else:np.testing.assert_array_equal(q0,initial)
        with np.load(folder/'release-poses.npz') as z:poses=z['poses'][list(WORLDS)]
        for role in roles:
            branch=raw['branches'][role];run=dict(prefix=raw['prefix'],role=role,branch=branch)
            keys=('active','quaternion','height','head_contact','original_feet','angular_velocity','joint_envelope_ok','qpos','mode','roll_phase')
            tr=read_window(folder,run,list(WORLDS),1,600,keys)
            capture=folder/role/'pre-roll-standing.npz';assert dev.sha(capture)==branch['standing_sha256']
            with np.load(capture) as f:
                target=f['actual_target'][:100,list(WORLDS)]
                assert target.shape==(100,2,14)
            for c,w in enumerate(WORLDS):
                for t in range(100):
                    for j,name in enumerate(p['walking']['joint_names']):
                        joint_rows.append(dict(stage=stage,role=role,world=w,release_ms=t*20,joint=name,
                            target_rad=float(target[t,c,j]),measured_rad=float(tr['qpos'][99+t,c,raw['qpos_joint_addresses'][j]])))
            physical=dict((k,v[:550]) for k,v in tr.items());physical['foot_contact']=physical['original_feet']
            timely,terminal=independent_holds(physical,criteria)
            for col,w in enumerate(WORLDS):
                q=tr['quaternion'][:,col].astype(float);tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2),-1,1)))
                h=tr['height'][:,col]*1000;feet=tr['original_feet'][:,col].sum(axis=-1);speed=np.linalg.norm(tr['angular_velocity'][:,col],axis=-1)
                ready=tr['mode'][599,col]==1 and tr['roll_phase'][599,col]==1
                summ.append(dict(stage=stage,role=role,world=w,actual=poses[col],timely=int(timely[col]),terminal=int(terminal[col]),
                    entered_roll=int(ready),complete_getup=int(timely[col] and terminal[col] and ready),
                    height_at_9s_mm=float(h[549]),tilt_at_9s_deg=float(tilt[549]),collection_sha256=dev.sha(src)))
                for k in range(100,551):
                    series.append(dict(stage=stage,role=role,world=w,release_ms=(k-100)*20,height_mm=h[k-1],tilt_deg=tilt[k-1],
                                      head=int(tr['head_contact'][k-1,col]),feet=int(feet[k-1]),angular_speed=speed[k-1]))
    write_csv(REPORT/'getup-223-428-holds.csv',summ);write_csv(REPORT/'getup-223-428-series.csv',series)
    onsets=[]
    for w in WORLDS:
        winner=next(r['role'] for r in summ if r['world']==w and r['complete_getup'])
        other=next(r for r in RUNS['getup_neck_limit_matched_trial'] if r!=winner)
        for joint in p['walking']['joint_names']:
            both=[[r for r in joint_rows if r['world']==w and r['role']==role and r['joint']==joint] for role in (winner,other)]
            for signal,threshold in [('target_rad',.04),('measured_rad',.02)]:
                diff=np.array([a[signal]-b[signal] for a,b in zip(*both)])
                valid=(abs(diff[:-2])>=threshold)&(abs(diff[1:-1])>=threshold)&(abs(diff[2:])>=threshold)&(diff[:-2]*diff[1:-1]>0)&(diff[1:-1]*diff[2:]>0)
                at=np.flatnonzero(valid)
                onsets.append(dict(world=w,successful_role=winner,joint=joint,signal=signal,threshold_rad=threshold,
                    first_three_frame_onset_ms=int(at[0])*20 if len(at) else '',signed_difference_rad=float(diff[at[0]]) if len(at) else ''))
    write_csv(REPORT/'getup-223-428-joint-onsets.csv',onsets)
    for r in summ:print(r['role'],r['world'],r['timely'],r['terminal'],r['entered_roll'])

if __name__=='__main__':main()
