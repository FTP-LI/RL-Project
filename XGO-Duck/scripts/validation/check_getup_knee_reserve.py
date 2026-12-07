"""Reconstruct the shared feedback in each arm and measure the delivered effect of the late target."""
import json
from collections import defaultdict
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_knee_reserve']
    collection=checked(ROOT/node['collection'],node['collection_sha256'])
    cfg=json.loads(checked(ROOT/node['protocol'],node['protocol_sha256']).read_bytes())
    c=json.loads(collection.read_bytes());folder=collection.parent
    out=ROOT/'records/reports/getup-knee-reserve'
    score=json.loads((out/'decision.json').read_bytes());roles=score['role_order'][1:]
    k0=c['late_control'];assert k0==400
    assert all(c['late_fork'][r]==c['late_fork'][roles[0]] for r in roles)
    by_arm=defaultdict(list)
    for row in json.loads(checked(folder/'settled-leg-adjustment.json',c['adjustment_sha256']).read_bytes()):
        by_arm[row['role'],row['world']].append(row)
    worlds=sorted({w for _,w in by_arm})
    addr=np.array(c['qpos_joint_addresses']);limits=np.array(cfg['environment']['joint_limits'])
    leg=[i for i,n in enumerate(cfg['walking']['joint_names']) if n.startswith(('left_','right_'))]
    initial_offsets={};result=[];delivered=[]
    for role in roles:
        br=c['branches'][role];d=folder/role;states={}
        with np.load(checked(d/'pre-roll-standing.npz',br['standing_sha256'])) as f:sent=f['actual_target'][:,worlds]
        for part in br['chunks']:
            lo=max(k0,part['first']);hi=min(549,part['last'])
            if lo>hi:continue
            with np.load(checked(d/part['file'],part['sha256'])) as f:
                q=f['qpos'][lo-part['first']:hi-part['first']+1,worlds]
            states.update(zip(range(lo,hi+1),q))
        if role==roles[0]:common=states[k0];common_last=sent[k0-101].copy()
        states[k0]=common
        for i,w in enumerate(worlds):
            with np.load(d/'pivot-journal'/f'supported-rise-{w}.npz') as f:path=f['planned_qpos'][:,addr].astype(np.float32)
            if role==roles[0]:
                start=next(row for row in by_arm[role,w] if row['control']==k0-1)
                initial_offsets[w]=np.array(start['requested_offset_rad'],dtype=np.float32)
            offset=initial_offsets[w].copy();reference_offset=offset.copy();changes=[]
            for row in by_arm[role,w]:
                k=row['control']
                if k<k0:continue
                q=states[k][i];nom=path[min(len(path)-1,k-175)]
                np.testing.assert_allclose(nom,row['nominal_rad'],atol=2e-6,rtol=0)
                supported=min(row['foot_load_bw'])>=.01 and 1-2*(q[4]**2+q[5]**2)>=np.cos(np.deg2rad(25)) and q[2]>=.110
                assert bool(supported)==row['supported']
                def corrected(previous,knee_cap):
                    v=previous.copy()
                    if supported:
                        trial=v[leg]+.1*(nom[leg]-q[addr[leg]])
                        v[leg]=np.clip(trial,-.12,.12)
                        for name in ('left_knee','right_knee'):
                            idx=cfg['walking']['joint_names'].index(name)
                            v[idx]=np.clip(trial[leg.index(idx)],-knee_cap,knee_cap)
                    return v
                prev=common_last[i] if k==k0 else sent[k-101,i]
                def deliver(target,v):
                    return prev+np.clip(np.clip(target+v,limits[:,0],limits[:,1])-prev,-.04,.04)
                reference_offset=corrected(reference_offset,.12)
                unchanged=deliver(nom,reference_offset)
                offset=corrected(offset,.16 if role==roles[-1] else .12)
                np.testing.assert_allclose(offset,row['requested_offset_rad'],atol=2e-6,rtol=0)
                actual=sent[k-100,i]
                np.testing.assert_allclose(actual,deliver(nom,offset),atol=3e-5,rtol=0)
                delta=float(np.max(abs(actual-unchanged)))
                if delta>3e-5:
                    indices=np.flatnonzero(abs(actual-unchanged)>3e-5)
                    assert all(cfg['walking']['joint_names'][j] in ('left_knee','right_knee') for j in indices)
                    changes.append((k,delta))
                    delivered.append(dict(role=role,world=w,control=k,peak_rad=delta))
            if role!=roles[-1]:assert not changes
            result.append(dict(role=role,world=w,first_changed=changes[0][0] if changes else '',changed_controls=len(changes),peak_rad=max((x[1] for x in changes),default=0.)))
    write_rows(out/'actual-target-change.csv',result)
    import csv,hashlib
    trace=out/'delivered-knee-change.csv'
    with trace.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['role','world','control','peak_rad']);writer.writeheader();writer.writerows(delivered)
    exposed={r['world'] for r in result if r['role']==roles[-1] and r['changed_controls']}
    gain=sorted(exposed&set(score['new_over_accepted_and_both']))
    verdict=dict(trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),changed_worlds=sorted(exposed),verified_fixed_gains=gain,eligible=len(gain)>=2 and score['both_pose_coverage'] and score['maintained_both_repeats'])
    (out/'target-verdict.json').write_text(json.dumps(verdict,indent=2));print(verdict)
if __name__=='__main__':main()
