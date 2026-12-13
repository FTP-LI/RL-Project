"""Independently rebuild pass counts on each accepted-model friction condition."""
from pathlib import Path
import numpy as np
import json,csv,sys,shutil
from review_standing_transfer_repeatability import read,verified,ROOT,window,table
OUT=ROOT/'records/reports/accepted-route-nominal'
def review(stage):
    node=read(ROOT/'project.json')['goal_execution'][stage.replace('-','_')]
    src=verified(ROOT/node['collection'],node['collection_sha256'])
    raw=read(src);cfg=read(verified(ROOT/node['protocol'],node['protocol_sha256']))
    scored=read(verified(ROOT/node['result'],node['result_sha256']))
    assert scored['collection_sha256']==node['collection_sha256'] and scored['protocol_sha256']==node['protocol_sha256']
    assert not scored['learning_updates'] and not scored['hardware_io'] and not scored['reserved_seed_used']
    assert raw['actor_weights_unchanged'] and raw['resets']==1 and raw['physics_substeps']==5*raw['controls']
    f=scored['friction']
    assert cfg['environment']['seed']==scored['seed']==1257 and f==cfg['composition']['foot_friction']==raw['actual_slide_friction']
    assert cfg['models']==read(ROOT/'configs/experiments/online_standing_transfer.json')['models']
    with np.load(verified(src.parent/'initial.npz',raw['initial_sha256'])) as z:req=z['requested_pose']
    with np.load(verified(src.parent/'release-poses.npz',raw['release_sha256'])) as z:act=z['poses']
    groups=cfg['seven_command']['groups']
    names={w:n for n,ids in groups.items() for w in ids}
    assert len(names)==896
    cases=[];statistics=[];summary=[];motions=[];planning=[]
    for role,b in raw['branches'].items():
        row=scored['results'][role];folder=src.parent/role
        s=window(folder,b,101,600)
        assert b['controls']==row['controls']
        cr=cfg['environment']['criteria']
        assert (cr['freeze_seconds'],cr['hold_seconds'],cr['deadline_seconds'],cr['step_dt'])==(2,3,8,.02)
        q=s['qpos']
        tilt=np.degrees(np.arccos((1-2*(q[:,:,4:6].astype(float)**2).sum(2)).clip(-1,1)))
        omega=np.linalg.norm(s['angular_velocity'],axis=2)
        steady=((tilt<=cr['tilt_max_deg'])&(omega<=cr['angular_speed_max_rad_s'])&
               (abs(s['height']-cr['nominal_height_m'])<=cr['height_tolerance_m'])&
               s['original_feet'].all(-1)&s['joint_envelope_ok'])
        stable=steady&s['active']
        counts=np.vstack([np.zeros(896,int),np.cumsum(stable[:450],axis=0)])
        timely=((counts[150:]-counts[:-150])==150).any(0)
        terminal=stable[300:450].all(0)
        started=(s['mode'][-1]==1)&(s['roll_phase'][-1]==1)
        assert int(started.sum())==scored['diagnostics'][role]['roll_entry']
        assert cfg['sequence']['controller']['standing_dwell_controls']==25
        before=(steady[-25:] & (s['mode'][-25:]==1)).all(0)
        assert int(before.sum())==row['pre_roll_standing']
        rise=timely&terminal&np.isin(act,list(cfg['environment']['split']['groups']))
        assert int(rise.sum())==row['getup']['overall']['timely_holds']
        key=dict(friction=f,role=role)
        for basis,labels in [('requested',req),('actual',act)]:
            for pose in np.unique(labels):
                ids=labels==pose
                pop=row['getup'][basis][pose]
                assert (int(ids.sum()),int(rise[ids].sum()))==(pop['episodes'],pop['timely_holds'])
                statistics.append(dict(**key,basis=basis,pose=pose,total=int(ids.sum()),timely=int(rise[ids].sum())))
        def vector(control,name):
            part,=[part for part in b['chunks'] if part['first']<=control<=part['last']]
            with np.load(verified(folder/part['file'],part['sha256'])) as z:
                return z[name][control-part['first']]
        full=b['controls']==2125
        arrivals=set(b.get('command_entry_worlds',[]))
        active=np.isin(np.arange(896),list(arrivals))
        ready=vector(1100,'roll_ready') if b['controls']>=1100 else np.zeros(896,bool)
        valid=rise&before&ready&active
        if b['controls']>=1125:
            valid &= vector(1125,'base_stand_reads')>=25
            assert int(valid.sum())==row['eligible_at_entry']
        scores={}
        for command,ids in groups.items():
            metric=None
            if full:
                details=row['commands'][command]
                metric=details['original_command_score']
                episodes=metric['episode_scores']
                assert {z['world'] for z in episodes}==set(ids)&arrivals
                scores.update({z['world']:int(z['success']) for z in episodes})
                assert sum(int(valid[w])*scores.get(w,0) for w in ids)==details['complete']
            motions.append(dict(**key,command=command,assigned=len(ids),admitted=len(arrivals&set(ids)) if b['controls']>=1125 else '',
                complete=details['complete'] if full else '',functional=int(metric['functional_development_pass']) if full else ''))
        selections=read(verified(folder/'pivot-journal/measured-selection.json',b['measured-selection.json']))
        for rec in sorted(selections,key=lambda r:r['world']):
            w=rec['world']
            cols=['world','status','max_joint_step_rad','static_and_supported_tail','tail_controls','minimum_head_floor_mm']
            planning.append(dict(**key,**{n:rec.get(n,'') for n in cols},timely=int(timely[w]),terminal=int(terminal[w]),rise=int(rise[w]),pre_roll=int(before[w]),roll_entry=int(started[w])))
        for w in range(896):
            cases.append(dict(**key,world=w,command=names[w],requested=req[w],actual=act[w],timely=int(timely[w]),
                stable_frames=int(stable[300:450,w].sum()),terminal=int(terminal[w]),rise=int(rise[w]),pre_roll=int(before[w]),roll_entry=int(started[w]),
                post_roll_stand=int(ready[w]) if b['controls']>=1100 else '',admitted=int(active[w]) if b['controls']>=1125 else '',
                eligible=int(valid[w]) if b['controls']>=1125 else '',command_ok=scores.get(w,''),
                complete=int(valid[w])*scores.get(w,0) if full else ''))
        if full:assert sum(x['complete'] for x in cases if x['role']==role)==row['complete']
        summary.append(dict(**key,controls=b['controls'],timely=int(timely.sum()),terminal=int(terminal.sum()),rise=int(rise.sum()),pre_roll=int(before.sum()),roll_entry=int(started.sum()),
            roll=row['roll_complete'],post_roll=row['post_roll_standing'],admitted=len(arrivals) if b['controls']>=1125 else '',
            eligible=row['eligible_at_entry'],complete=row['complete'],functional_gate=int(row['passed_development_gate'])))
        print(summary[-1],flush=True)
    return cases,statistics,summary,motions,planning

if __name__=='__main__':
    both=[review('online-standing-transfer')]
    if '--base' not in sys.argv:both.append(review('accepted-route-nominal'))
    for name,data in zip(['worlds','postures','summary','commands','planning'],zip(*both)):
        if len(both)==2:table(OUT/(name+'.csv'),sum(data,[]))
