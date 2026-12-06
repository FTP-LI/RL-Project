"""Verify dose eligibility on the preceding control state and the two posture score tables."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from analyze_getup_release_turn import ROOT,read,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path);out=p.parse_args().out
    node=read(ROOT/'project.json')['goal_execution']['getup_tilt_knee']
    path=ROOT/node['collection'];folder=path.parent
    assert sha(path)==node['collection_sha256'] and sha(ROOT/node['result'])==node['result_sha256']
    raw=read(path);score=read(ROOT/node['result']);roles=list(score['roles'])
    assert roles==['original-first','original-repeat','tilt-knee']
    cfg=read(folder/'protocol.json');setting=cfg['left_hip']
    assert setting==read(out/'decision.json')['setting']
    fork=read(folder/'fork.json')
    assert sha(folder/'fork.json')==raw['fork_sha256']
    for name in roles:
        restore=folder/name/'restored-fork.json'
        assert sha(restore)==raw['branches'][name]['restore_sha256']
        assert read(restore)=={k:fork[k] for k in ['physical','controller_sha256']}
    logfile=folder/'hip-knee-targets.json';assert sha(logfile)==raw['dose_sha256']
    dose=read(logfile);assert dose['joints']==['right_knee']
    mask=np.zeros((101,896),bool)
    for k,ids,delta in dose['rows']:
        assert 100<=k<=200 and len(ids)==len(set(ids)) and not mask[k-100,ids].any()
        np.testing.assert_allclose(delta,.07,atol=1e-6)
        mask[k-100,ids]=True
    rows=[];sources={}
    for name in roles:
        b=raw['branches'][name];chunk=b['chunks'][0];source=folder/name/chunk['file']
        assert sha(source)==chunk['sha256']
        with np.load(source) as z:
            quat=z['quaternion']
            tilt=np.rad2deg(np.arccos(np.clip(1-2*(quat[...,1].astype(float)**2+quat[...,2].astype(float)**2),-1,1)))
            knee=z['qpos'][:,:,raw['qpos_joint_addresses'][cfg['walking']['joint_names'].index('right_knee')]]
        sources[name]=(tilt,knee)
    actual=np.load(folder/roles[-1]/'release-poses.npz')['poses']
    for world in np.flatnonzero(mask.any(axis=0)):
        hits=np.flatnonzero(mask[:,world])+100
        below=np.flatnonzero(sources[roles[-1]][0][:,world]<=60)
        assert actual[world]=='supine' and len(below)
        first=101+below[0]
        assert all(first<=k<first+4 for k in hits)
    # Report the observed angle response for all branches at the candidate's last pulse control.
    for w in node['worlds']:
        hits=np.flatnonzero(mask[:,w])+100
        for name in roles:
            tilt,knee=sources[name]
            scores=score['roles'][name]
            k=hits[-1]-100 if len(hits) else None
            pre=hits[0]-101 if len(hits) else None
            first_index=np.flatnonzero(tilt[:,w]<=35)
            rows.append(dict(knee_before_rad=float(knee[pre,w]) if len(hits) else None,
                knee_change_during_rad=float(knee[k,w]-knee[pre,w]) if len(hits) else None,
                first35_ms=int((first_index[0]+1)*20) if len(first_index) else None,
                first35_closing_deg_s=float((tilt[first_index[0]-2,w]-tilt[first_index[0],w])/.04) if len(first_index) and first_index[0]>=2 else None,
                scene=w,role=name,pose=actual[w],candidate_dose_steps=' '.join(map(str,hits)),
                knee_at_candidate_last_rad=float(knee[hits[-1]-100,w]) if len(hits) else None,
                min_tilt_first_2s_deg=float(min(tilt[:,w])),entered=int(w in scores['focus'])))
    with (out/'fixed-eight.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    a,b,c=[score['roles'][r] for r in roles]
    recovered=sorted(set(c['focus'])-(set(a['focus'])|set(b['focus'])))
    counts={};maintained=True
    for basis in ('requested','actual'):
        counts[basis]={}
        for pose in ['prone','supine','left-side','right-side']:
            table=[[v['poses'][basis][pose][k] for k in ('timely_holds','episodes')] for v in (a,b,c)]
            counts[basis][pose]=table
            maintained &= all(table[-1][0]*d>=n*table[-1][1] for n,d in table[:2])
    eligible=len(recovered)>=2 and maintained and c['poses']['functional_coverage_gate']
    assert [recovered,maintained,eligible]==[score['recovered'],score['maintained'],score['eligible']]
    summary=dict(roles=roles,entered=[a['entered'],b['entered'],c['entered']],fixed_recovered=recovered,
                 postures=counts,maintained=maintained,eligible=eligible,exposed=int(mask.any(axis=0).sum()),
                 all_four=int((mask.sum(axis=0)==4).sum()),fixed_exposed=[w for w in node['worlds'] if mask[:,w].any()],
                 collection_sha256=sha(path),fork_sha256=raw['fork_sha256'],transitions=raw['transitions'])
    (out/'verification.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))

if __name__=='__main__':
    main()
