"""Separate endpoint planning error from tracking error by forward kinematics of saved poses."""
import json
import numpy as np
import mujoco
from scipy.spatial import ConvexHull
from check_getup_pivot_height import geometry
from review_getup_223_428_load_response import checked, save, ROOT


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['neck_contact_full_route']
    record=checked(ROOT/node['collection'],node['collection_sha256']);col=json.loads(record.read_bytes())
    cfg=json.loads(checked(record.parent/'protocol.json',col['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    data=mujoco.MjData(model);root=model.body('robot/trunk_base').id
    ids=[model.geom('robot/'+n+'_foot_collision').id for n in ('left','right')]
    groups={'base_rotation':slice(3,7),'head_neck':slice(12,16),'left_leg':slice(7,12),'right_leg':slice(16,21)}
    groups.update({j:slice(a,a+1) for j,a in zip(cfg['walking']['joint_names'],col['qpos_joint_addresses'])})
    rows=[]
    for role,br in col['branches'].items():
        folder=record.parent/role
        with np.load(folder/'pivot-journal/pivot-path-428.npz') as z:path=z['physical_qpos']
        piece=next(c for c in br['chunks'] if c['first']<=300<=c['last'])
        with np.load(checked(folder/piece['file'],piece['sha256'])) as z:
            actual=z['qpos'][300-piece['first'],428].astype(float)
        planned=path[-1]
        cases={'planned_endpoint':planned,'actual_hold_end':actual}
        for label,indices in groups.items():
            q=actual.copy();q[indices]=planned[indices];cases['restore_'+label]=q
        for label,q in cases.items():
            data.qpos[:]=q;mujoco.mj_forward(model,data);soles=[];gaps=[]
            for g in ids:
                m=model.geom_dataid[g];a=model.mesh_vertadr[m];n=model.mesh_vertnum[m]
                v=model.mesh_vert[a:a+n]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
                soles.append(v[v[:,2]<=v[:,2].min()+.001,:2]);gaps.append(v[:,2].min()*1000)
            hull=ConvexHull(np.concatenate(soles)).equations
            rows.append(dict(role=role,variant=label,margin_mm=-1000*np.max(hull[:,:2]@data.subtree_com[root,:2]+hull[:,2]),
                             left_floor_mm=gaps[0],right_floor_mm=gaps[1],height_mm=1000*q[2]))
    save('endpoint-recheck.csv',rows)
    for r in rows:
        if r['variant'] in ('planned_endpoint','actual_hold_end','restore_base_rotation','restore_head_neck','restore_left_leg','restore_right_leg'):
            print(r)


if __name__=='__main__':
    main()
