"""Find static floor-contact orientations of each shape without changing any joint target."""
import csv
import json
import numpy as np
import mujoco
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from screen_getup_upright_stance import ROOT,OUT,checked,geometry
from check_getup_waypoint_segments import retime,inspect


def stable_surfaces(points,com):
    hull=ConvexHull(points);faces=hull.simplices
    select=hull.equations[:,2]<-np.cos(np.deg2rad(15.))
    faces=faces[select];normal=hull.equations[select,:3];offset=hull.equations[select,3]
    if not len(faces):return np.empty((0,3))
    dist=normal@com+offset
    proj=com[None]-dist[:,None]*normal
    a,b,c=points[faces].transpose(1,0,2)
    e=b-a;f=c-a;v=proj-a
    ee=(e*e).sum(1);ef=(e*f).sum(1);ff=(f*f).sum(1);ev=(e*v).sum(1);fv=(f*v).sum(1)
    denom=ee*ff-ef*ef
    good=denom>1e-20
    u=(ff*ev-ef*fv)/np.where(good,denom,1);w=(ee*fv-ef*ev)/np.where(good,denom,1)
    good &= (u>=-1e-6)&(w>=-1e-6)&(u+w<=1.000001)
    return normal[good]


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['neck_contact_full_route']
    src=checked(ROOT/node['collection'],node['collection_sha256']);col=json.loads(src.read_bytes())
    cfg=json.loads(checked(src.parent/'protocol.json',col['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    ids=[model.geom('robot/'+n+'_collision').id for n in ('left_foot','right_foot','head')]
    root=model.body('robot/trunk_base').id;local=[]
    for g in ids:
        m=model.geom_dataid[g];a=model.mesh_vertadr[m];mesh=model.mesh_vert[a:a+model.mesh_vertnum[m]]
        local.append(mesh[ConvexHull(mesh).vertices])
    def geometry_at(q):
        data.qpos[:]=q;mujoco.mj_forward(model,data)
        return np.concatenate([v@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g] for g,v in zip(ids,local)])
    floor_plane=np.flatnonzero(model.geom_type==mujoco.mjtGeom.mjGEOM_PLANE).item()
    rows=[];paths={}
    with np.load(OUT/'standing-waypoints.npz') as z:
        for name in z.files:
            poses,_=retime(z[name]);out=[]
            for i,q in enumerate(poses):
                points=geometry_at(q);com=data.subtree_com[root].copy()
                normals=stable_surfaces(points,com)
                if len(normals)==0:
                    rows.append(dict(path=name,offset=i,has_surface=0,base_rotation_deg='',height_mm='',tilt_deg='',margin_mm='',other_floor_penetration_mm=''));out.append(q);continue
                n=min(normals,key=lambda x:x[2])
                axis=np.cross(n,[0,0,-1]);mag=np.linalg.norm(axis);angle=np.arctan2(mag,-n[2])
                correction=Rotation.from_rotvec(axis/max(mag,1e-12)*angle)
                qc=q.copy();qc[3:7]=np.roll((correction*Rotation.from_quat(np.roll(q[3:7],-1))).as_quat(),1)
                qc[2]-=geometry_at(qc)[:,2].min()
                metric=inspect(model,data,qc)
                other=0.
                for contact in data.contact:
                    pair=contact.geom
                    if floor_plane in pair and all(g not in ids for g in pair):other=max(other,-1000*float(contact.dist))
                rows.append(dict(path=name,offset=i,has_surface=1,base_rotation_deg=np.degrees(angle),
                    height_mm=metric['height_mm'],tilt_deg=metric['tilt_deg'],margin_mm=metric['margin_mm'],other_floor_penetration_mm=other))
                out.append(qc)
            paths[name]=np.array(out)
            selected=[r for r in rows if r['path']==name]
            print(name,sum(r['has_surface'] for r in selected),len(selected),selected[-1],flush=True)
    with (OUT/'free-base-support.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    np.savez_compressed(OUT/'free-base-support.npz',**paths)


if __name__=='__main__': main()
