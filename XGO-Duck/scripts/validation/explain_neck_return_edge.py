"""Resolve the first sustained foot-only margin crossing into COM and sole-patch movements."""
import json
import csv
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from screen_getup_terminal_height_reserve import ROOT,checked,geometry,write_rows


def main():
    key='getup_supported_neck_return';node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    f=checked(ROOT/node['collection'],node['collection_sha256']);col=json.loads(f.read_bytes())
    cfg=json.loads(checked(ROOT/node['protocol'],node['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();d=mujoco.MjData(model)
    trunk=model.body('robot/trunk_base').id;feet=[model.geom('robot/'+s+'_foot_collision').id for s in ('left','right')]
    verts=[]
    for g in feet:
        mesh=model.geom_dataid[g];start=model.mesh_vertadr[mesh];verts.append(model.mesh_vert[start:start+model.mesh_vertnum[mesh]].copy())
    def support(q):
        d.qpos[:]=q;mujoco.mj_forward(model,d)
        points=[v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g] for v,g in zip(verts,feet)]
        patch=np.vstack([v[v[:,2]<=.001,:2] for v in points])
        return d.subtree_com[trunk,:2].copy(),patch,d.xmat[trunk].reshape(3,3).copy()
    out=ROOT/'records/reports/getup-supported-neck-return';role=cfg['standing_pair']['roles'][-1]
    with (out/'foot-margin-and-load.csv').open() as t:table=list(csv.DictReader(t))
    rows=[]
    for world in (176,223,404,428,677):
        a=[r for r in table if r['role']==role and int(r['world'])==world]
        def outside(r):return bool(r['actual_margin_mm']) and float(r['actual_margin_mm'])<0
        k=next(int(r['control']) for i,r in enumerate(a[:-2]) if all(outside(v) for v in a[i:i+3]))
        def state(owner,control):
            chunk=next(c for c in col['branches'][owner]['chunks'] if c['first']<=control<=c['last'])
            with np.load(checked(f.parent/owner/chunk['file'],chunk['sha256'])) as z:return z['qpos'][control-chunk['first'],world]
        cm0,patch0,orientation=support(state(cfg['standing_pair']['roles'][1],400))
        cm,patch,_=support(state(role,k))
        eq=ConvexHull(patch).equations;edge=eq[np.argmax(eq[:,:2]@cm+eq[:,2])];normal=edge[:2]
        def slack(center,polygon):return 1000*((polygon@normal).max()-center@normal)
        initial=slack(cm0,patch0);actual=slack(cm,patch)
        com_out=1000*(cm-cm0)@normal;edge_out=1000*((patch@normal).max()-(patch0@normal).max())
        np.testing.assert_allclose(actual-initial,edge_out-com_out,atol=1e-7)
        forward=orientation[:2,0];forward/=np.linalg.norm(forward)
        left=np.array([-forward[1],forward[0]])
        r=a[k-400];np.testing.assert_allclose(actual,float(r['actual_margin_mm']),atol=.001)
        rows.append(dict(world=world,first_of_three_outside=k,elapsed_ms=(k-400)*20,
            edge_normal_forward=normal@forward,edge_normal_left=normal@left,
            initial_same_direction_margin_mm=initial,final_margin_mm=actual,
            com_outward_mm=com_out,sole_edge_outward_mm=edge_out,
            left_load_bw=r['left_load_bw'],right_load_bw=r['right_load_bw'],head=r['head']))
    write_rows(out/'first-foot-edge-crossing.csv',rows)
if __name__=='__main__':main()
