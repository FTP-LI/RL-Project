"""Measure the signed foot-only geometric margin and solved foot loads at the same recorded state."""
import csv
import json
import mujoco
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from screen_getup_terminal_height_reserve import ROOT,checked,geometry,write_rows


def main():
    key='getup_supported_neck_return';node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    f=checked(ROOT/node['collection'],node['collection_sha256'])
    col=json.loads(f.read_bytes());cfg=json.loads(checked(ROOT/node['protocol'],node['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();d=mujoco.MjData(model)
    trunk=model.body('robot/trunk_base').id
    geoms=[model.geom('robot/'+s+'_foot_collision').id for s in ('left','right')];meshes=[]
    for g in geoms:
        mesh=model.geom_dataid[g];start=model.mesh_vertadr[mesh];meshes.append(model.mesh_vert[start:start+model.mesh_vertnum[mesh]])
    def margin(q):
        d.qpos[:]=q;mujoco.mj_forward(model,d)
        clouds=[v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g] for g,v in zip(geoms,meshes)]
        xy=np.vstack([v[v[:,2]<=.001,:2] for v in clouds]);height=[v[:,2].min()*1000 for v in clouds]
        if len(xy)<3:return None,height
        try:edges=ConvexHull(xy).equations
        except QhullError:return None,height
        return -1000*(edges[:,:2]@d.subtree_com[trunk,:2]+edges[:,2]).max(),height
    out=ROOT/'records/reports/getup-supported-neck-return';roles=cfg['standing_pair']['roles'][1:]
    with (out/'neck-response.csv').open() as reader:
        loads={(r['role'],int(r['world']),int(r['control'])):r for r in csv.DictReader(reader)}
    ids=[176,223,404,428,677];rows=[]
    for role in roles:
        folder=f.parent/role;frames={}
        for part in col['branches'][role]['chunks']:
            lo=max(400,part['first']);hi=min(549,part['last'])
            if hi<lo:continue
            with np.load(checked(folder/part['file'],part['sha256'])) as z:
                frames.update(zip(range(lo,hi+1),z['qpos'][lo-part['first']:hi-part['first']+1,ids]))
        if role==roles[0]:common=frames[400]
        frames[400]=common
        for i,w in enumerate(ids):
            with np.load(folder/'pivot-journal'/f'supported-rise-{w}.npz') as z:path=z['planned_qpos']
            for k in range(400,550):
                gm,_=margin(path[min(k-175,len(path)-1)]);am,h=margin(frames[k][i]);rec=loads[role,w,k]
                rows.append(dict(role=role,world=w,control=k,planned_margin_mm=gm,actual_margin_mm=am,left_sole_mm=h[0],
                    right_sole_mm=h[1],left_load_bw=rec['left_load_bw'],right_load_bw=rec['right_load_bw'],head=rec['head_before']))
    write_rows(out/'foot-margin-and-load.csv',rows)
if __name__=='__main__':main()
