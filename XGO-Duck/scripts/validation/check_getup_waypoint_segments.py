"""Check near-floor support and interpolated servo travel at every 20 ms target."""
import argparse
import csv
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial import ConvexHull,QhullError
from scipy.spatial.transform import Rotation,Slerp
from screen_getup_upright_stance import ROOT,OUT,checked,geometry
import json


def inspect(model,data,q):
    data.qpos[:]=q;mujoco.mj_forward(model,data)
    cloud=[]
    for side in ('left_foot','right_foot','head'):
        g=model.geom('robot/'+side+'_collision').id;m=model.geom_dataid[g];a=model.mesh_vertadr[m]
        cloud.append(model.mesh_vert[a:a+model.mesh_vertnum[m]]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g])
    colors=np.concatenate([p[p[:,2]<=.001,:2] for p in cloud]);margin=None
    com=data.subtree_com[model.body('robot/trunk_base').id,:2]
    if len(colors)>=3:
        try:h=ConvexHull(colors).equations
        except QhullError:pass
        else:margin=-1000*np.max(h[:,:2]@com+h[:,2])
    floor=[1000*v[:,2].min() for v in cloud]
    return dict(left_floor_mm=floor[0],right_floor_mm=floor[1],head_floor_mm=floor[2],
        height_mm=1000*q[2],tilt_deg=np.degrees(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1))),
        margin_mm=margin,support_ok=int(margin is not None and margin>=0 and min(floor)>=-.5))


def retime(path,limit=.04):
    poses=[path[0]];segments=[0]
    for i,(a,b) in enumerate(zip(path,path[1:]),1):
        count=max(1,int(np.ceil(np.max(np.abs(b[7:]-a[7:]))/limit)))
        alpha=np.arange(1,count+1)/count
        q=(1-alpha[:,None])*a+alpha[:,None]*b
        rot=Slerp([0.,1.],Rotation.from_quat(np.roll([a[3:7],b[3:7]],-1,axis=1)))
        q[:,3:7]=np.roll(rot(alpha).as_quat(),1,axis=1)
        poses.extend(q);segments.extend([i]*count)
    return np.array(poses),segments


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stem');args=parser.parse_args()
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['neck_contact_full_route']
    src=checked(ROOT/n['collection'],n['collection_sha256']);col=json.loads(src.read_bytes())
    cfg=json.loads(checked(src.parent/'protocol.json',col['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    rows=[];summ=[]
    with np.load(OUT/(args.stem+'.npz')) as z:
        for name in z.files:
            poses,segments=retime(z[name])
            assert np.max(abs(np.diff(poses[:,7:],axis=0)))<=.040001
            tr=[dict(path=name,control_offset=i,waypoint=segment,**inspect(model,data,q)) for i,(segment,q) in enumerate(zip(segments,poses))]
            bad=[r['control_offset'] for r in tr if not r['support_ok']]
            minimum=cfg['environment']['criteria']['nominal_height_m']-cfg['environment']['criteria']['height_tolerance_m']
            last=tr[-1];endpoint=(last['tilt_deg']<=15 and last['height_mm']>=1000*minimum and last['margin_mm'] is not None and last['margin_mm']>=5)
            item=dict(path=name,controls=len(poses)-1,unsupported_controls=len(bad),first_unsupported=bad[0] if bad else None,
                min_floor_mm=min(min(r[k] for k in ('left_floor_mm','right_floor_mm','head_floor_mm')) for r in tr),
                endpoint_ok=bool(endpoint),within_pivot_duration=(len(poses)-1<=cfg['left_hip']['pivot']['max_motion_controls']))
            rows.extend(tr);summ.append(item);print(item,flush=True)
    with (OUT/(args.stem+'-controls.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (OUT/(args.stem+'-checks.json')).write_text(json.dumps(summ,indent=2,default=float))


if __name__=='__main__':main()
