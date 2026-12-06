"""Contrast joint commands and angles at a shared inclination for the two archived pairs."""
import argparse
import csv
import numpy as np
from analyze_getup_release_turn import ROOT,read,sha
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    out=p.parse_args().out
    n=read(ROOT/'project.json')['goal_execution']['getup_left_impact_observer_retry']
    path=ROOT/n['collection'];raw=read(path);plan=read(path.parent/'protocol.json')
    assert sha(path)==n['collection_sha256']
    names=plan['walking']['joint_names'];rows=[]
    for role in ['original-first','original-repeat']:
        branch=raw['branches'][role];folder=path.parent/role
        src=folder/'pre-roll-standing.npz';assert sha(src)==branch['standing_sha256']
        with np.load(src) as z:target=z['actual_target']
        chunk=branch['chunks'][0];src=folder/chunk['file'];assert sha(src)==chunk['sha256']
        with np.load(src) as z:
            ang=z['qpos'][:,:,raw['qpos_joint_addresses']]
            quat=z['quaternion'].astype(float)
            tilt=np.rad2deg(np.arccos(np.clip(1-2*(quat[:,:,1]**2+quat[:,:,2]**2),-1,1)))
            np.testing.assert_array_equal(z['control'],np.arange(101,201))
            pose=np.load(folder/'release-poses.npz')['poses']
            for w,s in [(297,798),(677,344)]:
                assert pose[w]==pose[s]=='supine'
                for gate in (60,45,35):
                    a,b=[np.flatnonzero(tilt[:,world]<=gate)[0] for world in (w,s)]
                    for j,name in enumerate(names):
                        rows.append(dict(role=role,scene=w,success=s,gate_deg=gate,joint=name,
                            failed_ms=int((a+1)*20),success_ms=int((b+1)*20),
                            failed_target=target[a,w,j],success_target=target[b,s,j],
                            failed_actual=ang[a,w,j],success_actual=ang[b,s,j],
                            target_gap_rad=target[b,s,j]-target[a,w,j],actual_gap_rad=ang[b,s,j]-ang[a,w,j]))
    with (out/'paired-joints.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

if __name__=='__main__':
    main()
