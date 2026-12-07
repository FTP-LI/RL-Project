"""Separate the three-second get-up hold from the last 25 standing samples before roll entry."""
import argparse
import csv
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows
from check_getup_rebound import FIXED

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage');args=parser.parse_args()
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][args.stage]
    file=checked(ROOT/node['collection'],node['collection_sha256']);col=json.loads(file.read_bytes())
    cfg=json.loads(checked(ROOT/node['protocol'],col['protocol_sha256']).read_bytes())
    out=ROOT/'records/reports'/args.stage.replace('_','-')
    crit=cfg['roll_route']['roll']['criteria'];length=cfg['roll_route']['standing_dwell_controls']
    with (out/'world-results.csv').open() as f:result={(r['role'],int(r['world'])):r for r in csv.DictReader(f)}
    summary=[];traces=[];names=cfg['walking']['joint_names']
    for role,branch in col['branches'].items():
        d=file.parent/role
        with np.load(checked(d/'pre-roll-standing.npz',branch['standing_sha256'])) as z:
            targets=z['actual_target'][449:500,list(FIXED)]
        part=next(p for p in branch['chunks'] if p['first']<=550<=600<=p['last'])
        with np.load(checked(d/part['file'],part['sha256'])) as z:
            sl=slice(550-part['first'],601-part['first'])
            buf={k:z[k][sl][:,list(FIXED)] for k in ('active','foot_contact','joint_envelope_ok','quaternion','height',
                'angular_velocity','head_contact','mode','roll_phase')}
        q=buf['quaternion'].astype(float);tilt=np.degrees(np.arccos(np.clip(1-2*(q[...,1]**2+q[...,2]**2),-1,1)))
        speed=np.linalg.norm(buf['angular_velocity'],axis=-1)
        tests=dict(active=buf['active'],feet=buf['foot_contact'].all(axis=-1),joint_limit=buf['joint_envelope_ok'],
            tilt=tilt<=crit['tilt_max_deg'],height=abs(buf['height']-crit['nominal_height_m'])<=crit['height_tolerance_m'],
            angular_speed=speed<=crit['angular_speed_max_rad_s'])
        good=np.logical_and.reduce(list(tests.values()))
        for i,w in enumerate(FIXED):
            r=result[role,w];end=good[-length:,i]
            predicted=(int(buf['mode'][-1,i])==1 and bool(end.all()))
            assert int(r['roll_entry'])==int(predicted),(role,w,r,end)
            fail=np.flatnonzero(~good[1:,i])
            jump=abs(np.diff(targets[:,i],axis=0))
            row=dict(role=role,world=w,timely=int(r['timely']),terminal=int(r['terminal']),entered=int(predicted),
                stand_mode_after_first_command=int(buf['mode'][1,i]),first_unstable_state_after_550=int(551+fail[0]) if len(fail) else '',
                final_window_stable_samples=int(end.sum()),required_consecutive_samples=length,maximum_command_step_rad=jump.max())
            row.update({key+'_misses_final_window':int((~valid[-length:,i]).sum()) for key,valid in tests.items()})
            summary.append(row)
            if w not in (223,428):continue
            for t in range(51):
                step_change=targets[t,i]-targets[0,i];idx=int(np.argmax(abs(step_change)))
                traces.append(dict(role=role,world=w,state=550+t,preceding_control=549+t,tilt_deg=tilt[t,i],
                    height_mm=1000*buf['height'][t,i],angular_speed_rad_s=speed[t,i],head=int(buf['head_contact'][t,i]),
                    left=int(buf['foot_contact'][t,i,0]),right=int(buf['foot_contact'][t,i,1]),stable=int(good[t,i]),
                    biggest_target_shift_joint=names[idx],cumulative_target_shift_rad=step_change[idx]))
    write_rows(out/'stand-handoff.csv',summary);write_rows(out/'stand-handoff-traces.csv',traces)
    print([(r['role'],r['world'],r['first_unstable_state_after_550'],r['final_window_stable_samples'])
           for r in summary if r['terminal'] and not r['entered']])

if __name__=='__main__':main()
