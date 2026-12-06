"""Check the entire joint-space transition to feasible standing endpoints, including loss of support."""
import csv
import numpy as np
import mujoco
from scipy.spatial import ConvexHull,QhullError
from scipy.spatial.transform import Rotation,Slerp
from screen_getup_upright_stance import geometry,ROOT,checked,OUT
import json


def main():
    with (OUT/'upright-stance.csv').open() as f:candidates=list(csv.DictReader(f))
    nodes=json.loads((ROOT/'project.json').read_bytes())['goal_execution']
    node=nodes['neck_contact_full_route'];src=checked(ROOT/node['collection'],node['collection_sha256'])
    col=json.loads(src.read_bytes());cfg=json.loads(checked(src.parent/'protocol.json',col['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    root=model.body('robot/trunk_base').id
    geoms=[model.geom('robot/'+n+'_collision').id for n in ('left_foot','right_foot','head')]
    verts=[]
    for g in geoms:
        m=model.geom_dataid[g];a=model.mesh_vertadr[m];verts.append(model.mesh_vert[a:a+model.mesh_vertnum[m]])
    rows=[]
    with np.load(OUT/'upright-endpoints.npz') as endpoints:
        for role,br in col['branches'].items():
            c=next(x for x in br['chunks'] if x['first']<=175<=x['last'])
            with np.load(checked(src.parent/role/c['file'],c['sha256'])) as z:
                for w in (223,428):
                    eligible=[r for r in candidates if r['role']==role and r['world']==str(w) and r['eligible']=='1']
                    if not eligible:continue
                    chosen=min(eligible,key=lambda r:(float(r['foot_shift_mm']),abs(float(r['tilt_deg']))))
                    key=role+str(w)+''.join(chosen[k] for k in ('adapt_height','adapt_pitch','adapt_roll'))+(chosen['mobile_foot'] or 'None')
                    start=z['qpos'][175-c['first'],w].astype(float);end=endpoints[key]
                    rot=Slerp([0.,1.],Rotation.from_quat(np.roll([start[3:7],end[3:7]],-1,axis=1)))
                    for step,u in enumerate(np.linspace(0,1,51)):
                        q=start*(1-u)+end*u;q[3:7]=np.roll(rot(u).as_quat(),1)
                        data.qpos[:]=q;mujoco.mj_forward(model,data)
                        clouds=[v@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g] for g,v in zip(geoms,verts)]
                        near=np.concatenate([v[v[:,2]<=.001,:2] for v in clouds])
                        margin=''
                        if len(near)>=3:
                            try:h=ConvexHull(near).equations
                            except QhullError:pass
                            else:margin=-1000*np.max(h[:,:2]@data.subtree_com[root,:2]+h[:,2])
                        floor=[1000*v[:,2].min() for v in clouds]
                        rows.append(dict(role=role,world=w,waypoint=step,left_floor_mm=floor[0],right_floor_mm=floor[1],head_floor_mm=floor[2],
                            margin_mm=margin,statically_supported=int(margin!='' and margin>=0 and min(floor)>=-.5)))
    assert rows
    with (OUT/'joint-interpolation.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    for who in sorted({(r['role'],r['world']) for r in rows}):
        bad=[r['waypoint'] for r in rows if (r['role'],r['world'])==who and not r['statically_supported']]
        print(who,len(bad),'unqualified waypoints; first',bad[:3])


if __name__=='__main__':main()
