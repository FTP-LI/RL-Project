"""Read soles, center of mass and head clearance in the measured successful and failed poses."""
import numpy as np
import mujoco
from scipy.spatial import ConvexHull
from check_getup_pivot_height import geometry,OUT
from review_getup_223_428_load_response import checked, save, ROOT
import json


def main():
    goals=json.loads((ROOT/'project.json').read_bytes())['goal_execution']
    rows=[]
    for key in ('getup_neck_limit_matched_trial','neck_contact_full_route'):
        node=goals[key];source=checked(ROOT/node['collection'],node['collection_sha256'])
        col=json.loads(source.read_bytes());cfg=json.loads(checked(source.parent/'protocol.json',col['protocol_sha256']).read_bytes())
        model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
        root=model.body('robot/trunk_base').id
        foot=[model.geom(f'robot/{n}_foot_collision').id for n in ('left','right')]
        head=model.geom('robot/head_collision').id
        def vertices(g):
            mesh=model.geom_dataid[g];a=model.mesh_vertadr[mesh];n=model.mesh_vertnum[mesh]
            return model.mesh_vert[a:a+n]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
        for role,branch in col['branches'].items():
            if role not in ('distributed-repeat','distributed-reference','selected-first','selected-repeat'):continue
            for piece in branch['chunks']:
                steps=[k for k in (175,275,300,550) if piece['first']<=k<=piece['last']]
                if not steps:continue
                with np.load(checked(source.parent/role/piece['file'],piece['sha256'])) as z:
                    for k in steps:
                        ix=np.flatnonzero(z['control']==k).item()
                        for world in (223,428):
                            q=z['qpos'][ix,world];data.qpos[:]=q;mujoco.mj_forward(model,data)
                            cloud=[vertices(g) for g in foot]
                            soles=[v[v[:,2]<=v[:,2].min()+.001] for v in cloud]
                            hull=ConvexHull(np.concatenate(soles)[:,:2]).equations
                            com=data.subtree_com[root,:2];centers=np.array([v[:,:2].mean(axis=0) for v in soles])
                            # Express both feet relative to COM in axes defined by projected trunk heading.
                            direction=data.xmat[root].reshape(3,3)[:2,0].copy();direction/=np.linalg.norm(direction)
                            frame=np.stack((direction,[-direction[1],direction[0]]))
                            local=1000*(centers-com)@frame.T
                            rows.append(dict(stage=key,role=role,world=world,control=k,height_mm=q[2]*1000,
                                left_fore_mm=local[0,0],left_lateral_mm=local[0,1],right_fore_mm=local[1,0],
                                right_lateral_mm=local[1,1],sole_spacing_mm=1000*np.linalg.norm(centers[0]-centers[1]),
                                geometric_margin_mm=-1000*np.max(hull[:,:2]@com+hull[:,2]),
                                head_floor_mm=vertices(head)[:,2].min()*1000,head=int(z['head_contact'][ix,world]),
                                feet=int(z['original_feet'][ix,world].sum())))
    save('measured-stances.csv',rows)
    assert len(rows)==32
    for row in rows:
        if row['control']==300:print(row)


if __name__=='__main__':
    main()
