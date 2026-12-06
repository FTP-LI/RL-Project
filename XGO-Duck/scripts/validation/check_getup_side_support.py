"""Project the complete foot meshes, not just their centers, around the recovered whole-body COM."""
import json
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from check_getup_35_transfer import ROOT,checked
from verify_getup_rebound import save

OUT=ROOT/'records/reports/getup-side-retry'


def main():
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_side_retry']
    p=checked(ROOT/n['collection'],n['collection_sha256']);raw=json.loads(p.read_bytes());plan=json.loads((p.parent/'protocol.json').read_bytes())
    model=Scene(configured(plan).scene,device='cpu').compile();data=mujoco.MjData(model)
    root=model.body('robot/trunk_base').id;meshes={}
    for name in ('left','right'):
        g=model.geom('robot/'+name+'_foot_collision').id
        assert model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH
        m=model.geom_dataid[g];start=model.mesh_vertadr[m];meshes[g]=model.mesh_vert[start:start+model.mesh_vertnum[m]]
    dose=json.loads(checked(p.parent/'hip-knee-targets.json',raw['dose_sha256']).read_bytes())
    scenes=sorted({w for _,ids,_ in dose['rows'] for w in ids})
    rows=[]
    for role,br in raw['branches'].items():
        for part in br['chunks']:
            at=[k for k in (175,180,200,225,250,300,400,550) if part['first']<=k<=part['last']]
            if not at:continue
            with np.load(checked(p.parent/role/part['file'],part['sha256'])) as z:
                q=z['qpos'];contacts=z['foot_contact'];head=z['head_contact']
                for k in at:
                    i=k-part['first'];assert z['control'][i]==k
                    for w in scenes:
                        data.qpos[:]=q[i,w];mujoco.mj_forward(model,data)
                        vertices=np.concatenate([xyz@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g] for g,xyz in meshes.items()])
                        com=data.subtree_com[root,:2];h=ConvexHull(vertices[:,:2]).equations
                        margin=-np.max(h[:,:2]@com+h[:,2])
                        axis=data.xmat[root].reshape(3,3)[:2,0].copy();axis/=np.linalg.norm(axis)
                        rows.append(dict(role=role,scene=w,release_ms=(k-100)*20,
                            outer_margin_mm=1000*margin,com_beyond_front_mm=1000*(com@axis-np.max(vertices[:,:2]@axis)),
                            head_contact=int(head[i,w]),both_feet=int(contacts[i,w].all())))
    save(OUT,'support-geometry.csv',rows)
    print([r for r in rows if r['role']=='official-retry' and r['release_ms']==1500])


if __name__=='__main__':main()
