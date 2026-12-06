"""Verify restored state and action change, then tabulate all three rollouts."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import mujoco
from check_sole_edge import sole_model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay',type=Path)
    parser.add_argument('report',type=Path)
    args=parser.parse_args()
    folder,=[p.parent for p in args.replay.rglob('entries.json')]
    entries=json.loads((folder/'entries.json').read_text())
    assert set(entries)=={'original-a','original-b','pitch','resume'}
    assert all(v==entries['original-a'] for v in entries.values())
    info=json.loads((folder.parent/'evaluation.json').read_text())
    assert info['status']=='completed'
    names=info['model_metadata']['joint_names'].split(',')
    j=names.index('left_hip_pitch')
    m,d,g,verts,center,*_=sole_model()
    site=m.site('left_foot').id
    adr=[m.jnt_qposadr[m.joint(n).id] for n in names]
    rows=[]
    a=np.load(folder/'original-a.npz')
    b=np.load(folder/'original-b.npz')
    c=np.load(folder/'pitch.npz')
    deviations={k:float(np.abs(a[k].astype(float)-b[k].astype(float)).max()) for k in a.files}
    assert max(deviations.values())==0, 'Repeated original branches diverged'
    assert all(np.array_equal(a[k][0],c[k][0]) for k in a.files)
    # Reconstruct the intervention relative to this branch's own policy. The two
    # inherited knee substitutions are read from the unchanged frozen parent plans.
    for trial,label in [(a,'original-a'),(b,'original-b'),(c,'pitch')]:
        exp=trial['policy_joint_targets'].copy()
        for knee in ('left_knee','right_knee'):
            ix=names.index(knee)
            # Left knee plan has already ended by step 70.
            if knee=='right_knee':
                exp[:,:,ix]=a['requested_joint_targets'][:,:,ix]
        if label=='pitch':
            exp[1:5,0,j]+=.02
        np.testing.assert_allclose(exp,trial['requested_joint_targets'],atol=1e-7,rtol=0)
        for i,step in enumerate(trial['steps']):
            for e in (0,1):
                d.qpos[3:7]=trial['root_quaternion'][i,e]
                d.qpos[adr]=trial['joint_positions'][i,e]
                mujoco.mj_kinematics(m,d)
                shift=trial['foot_positions'][i,e,0,2]-d.site_xpos[site,2]
                row=dict(branch=label,env=e,step=step,
                    left_contact=int(trial['contact'][i,e,0]),right_contact=int(trial['contact'][i,e,1]),
                    left_N=-trial['foot_force_world'][i,e,0,2],right_N=-trial['foot_force_world'][i,e,1,2],
                    left_min_mm=1000*(shift+d.geom_xpos[g,2]+min(verts@d.geom_xmat[g].reshape(3,3)[2])),
                    hip_target=trial['requested_joint_targets'][i,e,j],hip_actual=trial['joint_positions'][i,e,j],
                    vx=trial['velocity'][i,e,0],fell=int(trial['fell_over'][i,e]))
                rows.append(row)
    args.report.mkdir(exist_ok=True,parents=True)
    with (args.report/'branches.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    receipt=dict(entry=entries['original-a'],original_repeat_max_difference=deviations,
                 left_hip_steps=[71,72,73,74],seed=info['seed'],model_sha256=info['model_sha256'])
    (args.report/'verification.json').write_text(json.dumps(receipt,indent=2))

if __name__=='__main__':
    main()
