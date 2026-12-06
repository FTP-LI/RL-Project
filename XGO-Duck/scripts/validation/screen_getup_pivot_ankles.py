"""How much of the lost sole support can ankle rotation alone recover at the measured pose?"""
import csv
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from check_getup_pivot_height import geometry
from review_getup_223_428_load_response import checked, ROOT

OUT=ROOT/'records/reports/getup-pivot-pressure-response'


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['neck_contact_full_route']
    src=checked(ROOT/node['collection'],node['collection_sha256']);col=json.loads(src.read_bytes())
    cfg=json.loads(checked(src.parent/'protocol.json',col['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    data=mujoco.MjData(model);root=model.body('robot/trunk_base').id
    normals=np.array(cfg['left_hip']['pivot']['sole_normal_local'])
    ids=[model.geom('robot/'+n+'_foot_collision').id for n in ('left','right')]
    joints=[model.joint('robot/'+n+'_ankle').id for n in ('left','right')]
    mesh=[]
    for g in ids:
        m=model.geom_dataid[g];a=model.mesh_vertadr[m];mesh.append(model.mesh_vert[a:a+model.mesh_vertnum[m]])
    def metrics(q):
        data.qpos[:]=q;mujoco.mj_forward(model,data)
        cloud=[v@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g] for v,g in zip(mesh,ids)]
        floor=[p[:,2].min() for p in cloud]
        h=ConvexHull(np.concatenate([v[v[:,2]<=m+.001,:2] for v,m in zip(cloud,floor)])).equations
        return -1000*np.max(h[:,:2]@data.subtree_com[root,:2]+h[:,2]),np.array(floor)*1000
    rows=[]
    for role,branch in col['branches'].items():
        sub=src.parent/role
        for piece in branch['chunks']:
            steps=[k for k in (190,205,220,235,250,265,275,290,300) if piece['first']<=k<=piece['last']]
            if not steps:continue
            with np.load(checked(sub/piece['file'],piece['sha256'])) as z:
                for k in steps:
                    q=z['qpos'][k-piece['first'],428].astype(float)
                    before,ground=metrics(q)
                    offsets=[]
                    for i,(g,j) in enumerate(zip(ids,joints)):
                        normal=data.geom_xmat[g].reshape(3,3)@normals[i]
                        axis=data.xaxis[j];up=np.array([0.,0.,1.])
                        angle=np.arctan2(np.dot(np.cross(axis,normal),up),
                            np.dot(normal,up)-np.dot(normal,axis)*np.dot(axis,up))
                        addr=model.jnt_qposadr[j];lo,hi=model.jnt_range[j]
                        offsets.append(np.clip(q[addr]+angle,lo,hi)-q[addr])
                    for scale in (0,.5,1):
                        trial=q.copy()
                        for j,d in zip(joints,offsets):trial[model.jnt_qposadr[j]]+=d*scale
                        margin,floor=metrics(trial)
                        rows.append(dict(role=role,control=k,fraction=scale,margin_mm=margin,
                            left_offset_rad=offsets[0]*scale,right_offset_rad=offsets[1]*scale,
                            left_floor_change_mm=floor[0]-ground[0],right_floor_change_mm=floor[1]-ground[1]))
    with (OUT/'ankle-screen.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for r in rows:
        if r['control']==300:print(r)


if __name__=='__main__':main()
