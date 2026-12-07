"""Use release labels and states 1..175 from the physical entry that was actually restored."""
import argparse
import csv
from unittest.mock import patch
import numpy as np
import test_getup_terminal_tilt as stage
import review_getup_self_contact_physical as base
import measure_self_contact_physical as tracking
import render_getup_self_contact_physical as video
from review_roll_landing_net_progress import read_window

def main(action,stage=stage,display=None):
    route=stage.route;n=route.read(route.PROJECT)['goal_execution'][stage.KEY]
    file=route.ROOT/n['collection'];raw=route.read(file,n['collection_sha256']);root=file.parent
    cfg=base.run_protocol(root,n,raw);ref=cfg['disk_entry_source'];assert raw['disk_entry_source']==ref
    src=route.ROOT/ref['collection'];old=route.read(src,ref['sha256']);source=src.parent
    role='selected-first';record=dict(prefix=old['prefix'],role=role,branch=old['branches'][role])
    assert all(proof==old['disk_entry']['loaded'] for proof in raw['support_fork'].values())
    late=raw.get('late_control')
    if late:
        assert set(raw['late_fork'])==set(stage.ROLES[1:])
        proof=raw['late_fork'][stage.ROLES[1]]
        assert proof['physical']['counters']==[late,late*5] and all(p==proof for p in raw['late_fork'].values())
    def linked(folder,run,worlds,start,end,keys):
        result=[]
        if start<=175:result.append(read_window(source,record,worlds,start,min(175,end),keys))
        lo=max(176,start)
        if late and run['role'] in stage.ROLES[2:] and lo<=min(end,late):
            common=stage.ROLES[1]
            first=dict(role=common,prefix=raw['prefix'],branch=raw['branches'][common])
            result.append(read_window(folder,first,worlds,lo,min(end,late),keys))
            lo=late+1
        if end>=lo:result.append(read_window(folder,run,worlds,lo,end,keys))
        return {k:np.concatenate([block[k] for block in result]) for k in keys}
    roles=stage.ROLES;out=stage.REPORT
    if action!='score':
        module={'tracking':tracking,'video':video}[action]
        args=dict(KEY=stage.KEY,REPORT=out,ROLES=roles,read_window=linked)
        if action=='video':args['NAMES']=display or ('Current route','Original tilt 1','Original tilt 2','Tilt limit 8 deg')
        with patch.multiple(module,**args):module.main()
        return
    def array(folder,name,key,h):
        assert route.sha(folder/name)==h
        with np.load(folder/name) as z:return z[key]
    requested=array(source,'initial.npz','requested_pose',old['initial_sha256'])
    actual=array(source,'release-poses.npz','poses',old['release_sha256'])
    prior=array(source/role,'pre-roll-standing.npz','actual_target',old['branches'][role]['standing_sha256'])[74]
    receipts=route.read(root/'supported-receipts.json',raw['support_receipts_sha256'])
    selected=route.read(root/'supported-selection.json',raw['support_selection_sha256'])
    exposure={r:{v['world'] for v in selected if v['activated'] and v['role']==r} for r in roles}
    sets=[];stats={};rows=[];max_error=0.
    for r in roles:
        br=raw['branches'][r];run=dict(prefix=raw['prefix'],role=r,branch=br)
        sent=array(root/r,'pre-roll-standing.npz','actual_target',br['standing_sha256'])
        if late and r==roles[1]:late_previous=sent[late-101].copy()
        for receipt in (v for v in receipts if v['role']==r):
            k=receipt['control'];w=receipt['world'];target=sent[k-100,w]
            max_error=max(max_error,float(np.abs(target-receipt['target_rad']).max()))
            assert np.max(np.abs(target-(prior[w] if k==175 else late_previous[w] if late and k==late and r in roles[2:] else sent[k-101,w])))<=.04001
        tr=linked(root,run,list(range(896)),1,550,('active','quaternion','height','original_feet','angular_velocity','joint_envelope_ok'))
        tr['foot_contact']=tr.pop('original_feet')
        timely,terminal=base.independent_holds(tr,cfg['environment']['criteria'])
        last=linked(root,run,list(range(896)),600,600,('mode','roll_phase'));entered=(last['mode'][0]==1)&(last['roll_phase'][0]==1)
        ok=timely&terminal&entered;passing=set(np.flatnonzero(ok).tolist());sets.append(passing)
        rate={}
        for basis,poses in [('requested',requested),('actual',actual)]:
            rate[basis]={}
            for pose in np.unique(poses):
                take=poses==pose;rate[basis][str(pose)]=dict(total=int(take.sum()),timely=int(timely[take].sum()),terminal=int(terminal[take].sum()),complete=int(ok[take].sum()))
        stats[r]=dict(complete=len(passing),entered=int(entered.sum()),fixed=sorted(set(base.FIXED)&passing),rates=rate)
        for w in range(896):rows.append(dict(role=r,world=w,requested=requested[w],actual=actual[w],timely=int(timely[w]),terminal=int(terminal[w]),roll_entry=int(entered[w]),complete=int(ok[w]),path_applied=int(w in exposure[r])))
    assert max_error<3e-5
    accepted,a,b,c=sets;gains=(c-(a|b))&set(base.FIXED);new=gains-accepted
    keep=True;coverage=True
    for basis,tab in stats[roles[-1]]['rates'].items():
        for pose,item in tab.items():
            coverage &= item['timely']>=.95*item['total']
            keep &= all(item['timely']>=stats[r]['rates'][basis][pose]['timely'] for r in roles[:-1])
    with (out/'world-results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    route.write(out/'decision.json',dict(role_order=list(roles),roles=stats,fixed_joint_gains=sorted(gains),attributable_fixed_gains=sorted(gains&exposure[roles[-1]]),common_losses=sorted((a&b)-c),exposed=sorted(exposure[roles[-1]]),exposures_by_role={r:sorted(ws) for r,ws in exposure.items()},both_pose_coverage=coverage,maintained_both_repeats=keep,new_over_accepted_and_both=sorted(new),continue_training=len(new&exposure[roles[-1]])>=2 and keep and coverage,selection=selected,actuator_readback_max_error=max_error,archived_prefix=ref,learning_updates=0,reserved_seed_used=False))
    print([(r,stats[r]['complete'],stats[r]['fixed']) for r in roles],coverage,keep,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['score','tracking','video']);main(p.parse_args().action)
