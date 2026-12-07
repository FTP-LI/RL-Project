"""Check which real release states an early demonstration could reach, without changing their actions."""
import csv
import json
import numpy as np
from scipy.spatial import cKDTree
from check_getup_neck_target_handoff import ROOT,checked,write_rows
from find_getup_physical_demonstrations import FIXED,gravity_body


def source(key):
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    path=checked(ROOT/node['collection'],node['collection_sha256']);c=json.loads(path.read_bytes())
    role='selected-first';br=c['branches'][role];sub=path.parent/role
    with np.load(checked(path.parent/'release-poses.npz',c['release_sha256'])) as z:pose=z['poses']
    with np.load(checked(sub/'pre-roll-standing.npz',br['standing_sha256'])) as z:target=z['actual_target']
    with (ROOT/'records/reports'/key.replace('_','-')/'world-results.csv').open() as f:
        complete=np.array([int(r['complete']) for r in csv.DictReader(f) if r['role']==role],bool)
    result=json.loads(checked(ROOT/node['result'],node['result_sha256']).read_bytes())
    assert complete.sum()==result['roles'][role]['complete']
    fields=('qpos','qvel','original_feet','head_contact','active')
    parts={k:[] for k in fields}
    for part in br['chunks'][:2]:
        with np.load(checked(sub/part['file'],part['sha256'])) as z:
            for k in fields: parts[k].append(z[k])
    q,v,feet,head,active=(np.concatenate(a) for a in parts.values())
    a=gravity_body(q)
    contact=np.concatenate([head[...,None],feet],axis=-1)
    # Same units and mechanical tolerances used for the previous successful-pose search.
    m=25;feature=np.concatenate([a[:m]/(2*np.sin(np.deg2rad(2.5))),q[:m,:,2:3]/.01,q[:m,:,7:]/(.12*np.sqrt(14)),
        (target[:m]-q[:m,:,7:])/(.20*np.sqrt(14)),v[:m,:,6:]/(.25*np.sqrt(14)),v[:m,:,:3]/.04,v[:m,:,3:6]/.35],axis=-1)
    cfg=json.loads(checked(ROOT/node['protocol'],c['protocol_sha256']).read_bytes());crit=cfg['environment']['criteria']
    stable=(a[:,:,2]>=np.cos(np.deg2rad(crit['tilt_max_deg'])))&(abs(q[:,:,2]-crit['nominal_height_m'])<=crit['height_tolerance_m'])&feet.all(axis=2)&~head&active
    holds=np.lib.stride_tricks.sliding_window_view(stable,30,axis=0).all(axis=-1)
    soon=np.lib.stride_tricks.sliding_window_view(holds,81,axis=0).any(axis=-1)
    return dict(pose=pose,passed=complete,x=feature,contact=contact,ready=soon,gravity=a,target=target)


def main():
    lib=source('getup_self_contact_physical');query=source('getup_terminal_height_reserve')
    mask=lib['ready'][:25]&lib['passed'][None,:]
    mask[:,list(FIXED)]=False
    t,w=np.nonzero(mask);features=lib['x'][t,w]
    subsets=[slice(0,3),slice(3,4),slice(4,18),slice(18,32),slice(32,46),slice(46,49),slice(49,52)]
    tree=cKDTree(features)
    rows=[];used=set()
    for i in range(3,20):  # query states 104..120, after the retained route's release command
        for world in range(896):
            if world in used:continue
            contact=query['contact'][i,world]
            if not contact[0] or contact[1:].sum()!=1 or query['gravity'][i,world,2]>0:continue
            q=query['x'][i,world]
            ix=np.array(tree.query_ball_point(q,np.sqrt(7)),dtype=int)
            ix=ix[(w[ix]!=world)&(lib['pose'][w[ix]]==query['pose'][world])&np.all(lib['contact'][t[ix],w[ix]]==contact,axis=1)]
            if not len(ix):continue
            diff=features[ix]-q
            keep=np.stack([np.linalg.norm(diff[:,s],axis=1)<=1 for s in subsets]).all(axis=0)
            if not np.any(keep):continue
            ix=ix[keep]
            n=ix[np.argmin(np.linalg.norm(features[ix]-q,axis=1))]
            donor=int(w[n]);j=int(t[n]);used.add(world)
            own=query['target'][i+1:i+9,world]-query['target'][i,world]
            other=lib['target'][j+1:j+9,donor]-lib['target'][j,donor]
            rows.append(dict(world=world,fixed=int(world in FIXED),passed_before=int(query['passed'][world]),control=i+101,donor=donor,
                donor_state=j+101,donors=len(np.unique(w[ix])),peak_8_control_action_difference_rad=np.max(abs(other-own))))
    out=ROOT/'records/reports/getup-demonstration-coverage';write_rows(out/'early-matched-exposure.csv',rows)
    failed=np.flatnonzero(~query['passed'])
    print('Eligible:',len(rows),'prior successes:',sum(r['passed_before'] for r in rows),
        'eligible fixed failures:',[r['world'] for r in rows if r['fixed'] and not r['passed_before']],
        'all fixed failures:',sorted(set(failed)&set(FIXED)),flush=True)
if __name__=='__main__':main()
