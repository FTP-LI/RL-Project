"""Measure exact standing intervals and separate head unloading from the six official hold conditions."""
import argparse
import json
from pathlib import Path
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows
from check_getup_rebound import FIXED

def longest(mask,first,dt):
    edges=np.diff(np.r_[False,mask,False].astype(np.int8))
    starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
    if len(starts)==0:return 0,'',''
    j=int(np.argmax(ends-starts))
    return round(1000*dt*(ends[j]-starts[j])),int(first+starts[j]),int(first+ends[j]-1)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][args.stage]
    f=checked(ROOT/n['collection'],n['collection_sha256'])
    col=json.loads(f.read_bytes());cfg=json.loads(checked(ROOT/n['protocol'],col['protocol_sha256']).read_bytes())
    out=args.out or ROOT/'records/reports'/args.stage.replace('_','-')
    dt=cfg['environment']['criteria']['step_dt'];crit=cfg['environment']['criteria']
    begin=176;end=550;tail=end-round(crit['hold_seconds']/dt)+1
    rows=[];states=[]
    for role,b in col['branches'].items():
        get=('quaternion','height','angular_velocity','original_feet','active','joint_envelope_ok','head_contact')
        buf={k:[] for k in get};last=begin-1
        spans=[(role,begin,end)]
        order=cfg.get('standing_pair',{}).get('roles',[])
        if col.get('late_control') and role in order[2:]:
            spans=[(order[1],begin,col['late_control']),(role,col['late_control']+1,end)]
        for owner,lo,hi in spans:
            for part in col['branches'][owner]['chunks']:
                a=max(part['first'],lo);z=min(part['last'],hi)
                if a>z:continue
                assert a==last+1;last=z
                with np.load(checked(f.parent/owner/part['file'],part['sha256'])) as file:
                    sl=slice(a-part['first'],z-part['first']+1)
                    for k in get:buf[k].append(file[k][sl][:,list(FIXED)])
        assert last==end
        tr={k:np.concatenate(v) for k,v in buf.items()}
        q=tr['quaternion'].astype(float);up=1-2*(q[:,:,1]**2+q[:,:,2]**2)
        speed=np.linalg.norm(tr['angular_velocity'],axis=-1)
        good=dict(height=abs(tr['height']-crit['nominal_height_m'])<=crit['height_tolerance_m'],
            tilt=up>=np.cos(np.radians(crit['tilt_max_deg'])),angular_speed=speed<=crit['angular_speed_max_rad_s'],
            both_feet=tr['original_feet'].all(axis=-1),joint_range=tr['joint_envelope_ok'],active=tr['active'])
        for i,w in enumerate(FIXED):
            ok=np.logical_and.reduce([v[:,i] for v in good.values()]);ms,a,z=longest(ok,begin,dt)
            unloaded=good['both_feet'][:,i]&~tr['head_contact'][:,i]
            head_ms,_,_=longest(unloaded,begin,dt)
            row=dict(role=role,world=w,first_state=begin,last_state=end,longest_hold_ms=ms,hold_first=a,hold_last=z,
                terminal_3s=int(ok[tail-begin:].all()),longest_head_free_both_feet_ms=head_ms)
            failures=np.flatnonzero(~ok)
            ending_samples=len(ok)-(int(failures[-1])+1 if len(failures) else 0)
            row.update(ending_samples=ending_samples,ending_start=end-ending_samples+1 if ending_samples else '',
                       final_unstable_state=begin+int(failures[-1]) if len(failures) else '',
                       final_unstable_checks=','.join(name for name,mask in good.items() if len(failures) and not mask[failures[-1],i]))
            for k,v in good.items():
                row[k+'_failed_terminal_samples']=int(np.sum(~v[tail-begin:,i]))
                other=np.logical_and.reduce([m[:,i] for name,m in good.items() if name!=k])
                row['longest_without_'+k+'_ms']=longest(other,begin,dt)[0]
            rows.append(row)
            if w in (223,428):
                for t in range(end-begin+1):
                    states.append(dict(role=role,world=w,state=begin+t,height_mm=1000*float(tr['height'][t,i]),
                        tilt_deg=np.rad2deg(np.arccos(np.clip(up[t,i],-1,1))),angular_speed_rad_s=float(speed[t,i]),
                        left=int(tr['original_feet'][t,i,0]),right=int(tr['original_feet'][t,i,1]),head=int(tr['head_contact'][t,i]),
                        joint_range=int(good['joint_range'][t,i]),active=int(good['active'][t,i]),stable=int(ok[t])))
    out.mkdir(parents=True,exist_ok=True)
    write_rows(out/'stable-intervals.csv',rows);write_rows(out/'two-scene-stability.csv',states)
    with (out/'world-results.csv').open() as score:
        import csv
        by={(r['role'],int(r['world'])):int(r['terminal']) for r in csv.DictReader(score)}
    assert all(r['terminal_3s']==by[r['role'],r['world']] for r in rows)
    print([(r['role'],r['world'],r['longest_hold_ms'],r['longest_head_free_both_feet_ms']) for r in rows if r['world'] in (223,428)])

if __name__=='__main__':main()
