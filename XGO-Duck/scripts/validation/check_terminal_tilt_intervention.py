"""Verify exactly when the terminal tilt limit first changes a sent joint target for each world."""
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows

def main():
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_terminal_tilt']
    f=checked(ROOT/n['collection'],n['collection_sha256']);col=json.loads(f.read_bytes())
    results=ROOT/'records/reports/getup-terminal-tilt'
    scores=json.loads((results/'decision.json').read_bytes())
    _,a,b,c=scores['role_order'];roles=(a,b,c)
    receipts=json.loads(checked(f.parent/'supported-receipts.json',col['support_receipts_sha256']).read_bytes())
    sets={r:{int(row['world']) for row in receipts if row['role']==r} for r in roles}
    worlds=sorted(set.intersection(*sets.values()))
    states={};targets={};planned={}
    for role in roles:
        br=col['branches'][role];d=f.parent/role
        with np.load(checked(d/'pre-roll-standing.npz',br['standing_sha256'])) as z:targets[role]=z['actual_target'][:,worlds]
        columns=[]
        for part in br['chunks']:
            lo=max(175,part['first']);hi=min(549,part['last'])
            if lo>hi:continue
            with np.load(checked(d/part['file'],part['sha256'])) as z:columns.append(z['qpos'][lo-part['first']:hi-part['first']+1][:,worlds])
        states[role]=np.concatenate(columns)
        for w in worlds:
            with np.load(d/'pivot-journal'/f'supported-rise-{w}.npz') as z:planned[role,w]=z['planned_qpos']
    rows=[]
    for j,w in enumerate(worlds):
        x,y,z=[planned[r,w] for r in roles];np.testing.assert_array_equal(x,y)
        def padded(path,count):return path[np.minimum(np.arange(count),len(path)-1)]
        allk=max(len(x),len(z))
        xpad,zpad=padded(x,allk),padded(z,allk)
        changed=np.flatnonzero(np.max(abs(xpad[:,7:]-zpad[:,7:]),axis=1)>1e-5)
        if not len(changed):continue
        plan_step=175+int(changed[0])
        target_a,target_b,target_c=[targets[r][75:450,j] for r in roles]
        delta=np.max(abs(target_c-target_a),axis=1)
        # Score the changed tilt limit only while all controllers actually issue their planned requests.
        active={r:{row['control'] for row in receipts if row['world']==w and row['role']==r} for r in roles}
        shared=set.intersection(*active.values())
        common=np.array([k in shared for k in range(175,550)])
        delta_b=np.max(abs(target_c-target_b),axis=1)
        sent=np.flatnonzero((delta>3e-5)&(delta_b>3e-5)&common&(np.arange(175,550)>=plan_step))
        if not len(sent):continue
        first=175+int(sent[0])
        initial=states[a][first-175,j];rep=states[b][first-175,j];cand=states[c][first-175,j]
        def difference(q,p):
            qa=q[3:7].astype(float);pa=p[3:7].astype(float)
            cosine=abs(qa@pa)/(np.linalg.norm(qa)*np.linalg.norm(pa))
            return (1000*float(np.linalg.norm(q[:3]-p[:3])),
                float(np.degrees(2*np.arccos(np.clip(cosine,-1,1)))),
                float(np.max(abs(q[7:]-p[7:]))))
        dr=difference(initial,rep);dc=difference(initial,cand)
        rows.append(dict(world=w,first_planned_change=plan_step,first_sent_change=first,
            control_repeat_sent_error_before_change=float(np.max(abs(target_a[:max(1,first-175)]-target_b[:max(1,first-175)]))),
            candidate_sent_error_before_change=float(np.max(delta[:first-175])) if first>175 else 0,
            planned_vertical_difference_mm=1000*(z[-1,2]-x[-1,2]),
            planned_tilt_difference_deg=float(np.degrees(np.arccos(np.clip(1-2*np.sum(z[-1,4:6]**2),-1,1))-np.arccos(np.clip(1-2*np.sum(x[-1,4:6]**2),-1,1)))),
            reference_translation_diff_mm=dr[0],candidate_translation_diff_mm=dc[0],
            reference_orientation_diff_deg=dr[1],candidate_orientation_diff_deg=dc[1],
            reference_joint_diff_rad=dr[2],candidate_joint_diff_rad=dc[2]))
    assert rows
    write_rows(results/'first-actual-tilt-change.csv',rows)
    changed=sorted(r['world'] for r in rows)
    attributable=sorted(set(changed)&set(scores['new_over_accepted_and_both']))
    detail=dict(verified_tilt_change=changed,verified_fixed_gains=attributable,
        training_eligible=bool(len(attributable)>=2 and scores['both_pose_coverage'] and scores['maintained_both_repeats']))
    (results/'tilt-change-decision.json').write_text(json.dumps(detail,indent=2))
    print([r for r in rows if r['world'] in (223,428)])

if __name__=='__main__':main()
