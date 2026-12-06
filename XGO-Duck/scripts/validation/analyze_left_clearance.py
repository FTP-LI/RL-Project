"""Align two resets on right support and locate contacts in the neutral left sole frame."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import mujoco
from check_sole_edge import sole_model


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    folder, = [p.parent for p in args.run.rglob('left-pose.csv')]
    model,data,geom,verts,ref,_,center,neutral,forward,outer,_ = sole_model()
    lookup = {}
    for r in read(folder/'left-contacts.csv'):
        k = tuple(int(r[x]) for x in ('env','step','substep'))
        local = np.array([float(r['local_'+a]) for a in 'xyz'])
        xy = 1000*((neutral @ local)[:2]-center)
        lookup.setdefault(k,[]).append((xy,float(r['vertical_N'])))
    load = {(int(r['env']),int(r['step']),int(r['substep']),r['foot']):r
            for r in read(folder/'forward-substeps.csv')}
    info = json.loads((folder/'evaluation.json').read_text())
    ankle = info['model_metadata']['joint_names'].split(',').index('left_ankle')
    with np.load(folder/'forward-trace.npz') as tr:
        targets = tr['requested_joint_targets'][:,:,ankle]
        measured = tr['joint_positions'][:,:,ankle]
        # Compare small isolated angle changes with the base and every other joint fixed.
        names=info['model_metadata']['joint_names'].split(',')
        adr=[model.jnt_qposadr[model.joint(n).id] for n in names]
        sensitivity=[]
        for e,step in [(0,70),(1,52)]:
            data.qpos[3:7]=tr['root_quaternion'][step-1,e]
            data.qpos[adr]=tr['joint_positions'][step-1,e]
            for j,name in enumerate(names):
                if not name.startswith('left_'):
                    continue
                heights=[]
                q=data.qpos[adr[j]]
                for delta in (0,.02):
                    data.qpos[adr[j]]=q+delta
                    mujoco.mj_kinematics(model,data)
                    heights.append(1000*(data.geom_xpos[geom,2]+min(verts@data.geom_xmat[geom].reshape(3,3)[2])))
                data.qpos[adr[j]]=q
                sensitivity.append(dict(env=e,step=step,joint=name,delta_rad=.02,minimum_change_mm=heights[1]-heights[0]))

    rows=[]
    for r in read(folder/'left-pose.csv'):
        e,step,sub = k = tuple(int(r[x]) for x in ('env','step','substep'))
        ms = int(float(r['ms']))
        rot = np.array([float(r[f'r{i}{j}']) for i in range(3) for j in range(3)]).reshape(3,3)
        heights = 1000*(float(r['z'])+ verts @ rot[2])
        c = 1000*(float(r['z'])+ ref @ rot[2])
        points = lookup.get(k,[])
        assert len(points)==int(load[k+('left',)]['pairs'])
        if sub==4:
            assert abs(float(r['ankle_rad'])-measured[step-1,e])<1e-6
        xy = max(points,key=lambda v:v[1])[0] if points else [None,None]
        rows.append(dict(env=e,step=step,substep=sub,ms=ms,
                         left_N=float(load[k+('left',)]['vertical_N']),right_N=float(load[k+('right',)]['vertical_N']),
                         points=len(points),center_mm=c,lowest_mm=min(heights),
                         fore_slope_deg=np.degrees(np.arcsin(rot[2]@(forward@neutral))),
                         outer_slope_deg=np.degrees(np.arcsin(rot[2]@(outer@neutral))),
                         strongest_front_mm=xy[0],strongest_outer_mm=xy[1],ankle_target_rad=targets[step-1,e],
                         ankle_rad=float(r['ankle_rad']),ankle_rad_s=float(r['ankle_rad_s'])))
    aligned = []
    for e,approx in [(0,1460),(1,1085)]:
        part=[r for r in rows if r['env']==e]
        hits=[r['ms'] for i,r in enumerate(part) if i and abs(r['ms']-approx)<=20
              and part[i-1]['right_N']<1<=r['right_N']]
        anchor,=hits
        for r in part:
            delta=r['ms']-anchor
            if -40<=delta<=55:
                aligned.append(dict(rel_ms=delta,**r))
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'sensitivity.json').write_text(json.dumps(sensitivity,indent=2))
    with (args.out/'aligned.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(aligned[0]))
        w.writeheader()
        w.writerows(aligned)

if __name__=='__main__':
    main()
