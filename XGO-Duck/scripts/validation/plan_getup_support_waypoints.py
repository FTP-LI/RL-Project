"""Screen a continuous rise that retains jaw support while shifting weight over the soles."""
import argparse
import csv
import json
import numpy as np
import mujoco
from scipy.optimize import least_squares, linprog
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation, Slerp
from screen_getup_upright_stance import ROOT, OUT, checked, geometry


def solve_path(model, data, start, end, count=25, *, clearance=False, reverse=False):
    names=('left_foot','right_foot','head');ids=[model.geom('robot/'+n+'_collision').id for n in names]
    root=model.body('robot/trunk_base').id
    vertices=[]
    for g in ids:
        m=model.geom_dataid[g];a=model.mesh_vertadr[m];vertices.append(model.mesh_vert[a:a+model.mesh_vertnum[m]])
    def place(q):
        data.qpos[:]=q;mujoco.mj_forward(model,data)
        p=data.geom_xpos[ids].copy();r=data.geom_xmat[ids].reshape(3,3,3).copy()
        clouds=[v@rot.T+pos for v,rot,pos in zip(vertices,r,p)]
        return p,r,clouds
    p0,r0,v0=place(start);com0=data.subtree_com[root,:2].copy()
    p1,r1,v1=place(end);com1=data.subtree_com[root,:2].copy()
    feet_rot=[Slerp([0.,1.],Rotation.from_matrix([a,b])) for a,b in zip(r0[:2],r1[:2])]
    body_rot=Slerp([0.,1.],Rotation.from_quat(np.roll([start[3:7],end[3:7]],-1,axis=1)))
    poses=[end.copy() if reverse else start.copy()];rows=[]
    for t in (range(count-1,-1,-1) if reverse else range(1,count+1)):
        f=t/count;previous=poses[-1]
        roots=body_rot(f).as_matrix();target_rot=np.stack([rot(f).as_matrix() for rot in feet_rot])
        target_pos=p0[:2]*(1-f)+p1[:2]*f;patches=[]
        for i in range(2):
            cloud=vertices[i]@target_rot[i].T+target_pos[i]
            floor0=v0[i][:,2].min();floor1=v1[i][:,2].min()
            dz=(1-f)*floor0+f*floor1-cloud[:,2].min();target_pos[i,2]+=dz
            patches.append(cloud[cloud[:,2]<=cloud[:,2].min()+.001,:2])
        hull=ConvexHull(np.concatenate(patches)).equations
        # Move the COM into the current feet polygon before allowing the jaw to lift.
        center=linprog([0,0,-1],A_ub=np.c_[hull[:,:2],np.ones(len(hull))],b_ub=-hull[:,2],
            bounds=[(None,None),(None,None),(None,None)],method='highs')
        assert center.success
        middle=center.x[:2];transfer=min(1.,f/.48)
        rise=max(0.,(f-.48)/.52)
        target_com=(1-transfer)*com0+transfer*((1-rise)*middle+rise*com1)
        jaw=(1-rise)*v0[2][:,2].min()+rise*v1[2][:,2].min()
        reference=start[7:]*(1-f)+end[7:]*f
        lo=np.full(model.nv,-np.pi);hi=-lo;lo[:3]=-.12;hi[:3]=.12
        for j in range(1,model.njnt):
            if model.jnt_limited[j]:
                ix=model.jnt_dofadr[j];a=model.jnt_qposadr[j];limits=model.jnt_range[j]-previous[a]
                lo[ix]=min(limits[0],-1e-7);hi[ix]=max(limits[1],1e-7)
        def residual(d):
            q=previous.copy();mujoco.mj_integratePos(model,q,d,1.);p,rot,v=place(q)
            rot_error=Rotation.from_matrix(rot[:2]@target_rot.transpose(0,2,1)).as_rotvec()
            body_error=Rotation.from_matrix(data.xmat[root].reshape(3,3)@roots.T).as_rotvec()
            jaw_error=v[2][:,2].min()-jaw
            if clearance and rise>0:
                # Once the COM has transferred, the head may rise freely above a clearance floor.
                jaw_error=min(0.,v[2][:,2].min()-min(jaw,.003))
            return np.r_[((p[:2]-target_pos)/.0003).ravel(),(rot_error/.004).ravel(),
                (data.subtree_com[root,:2]-target_com)/.0015,jaw_error/.0005,
                (q[2]-((1-f)*start[2]+f*end[2]))/.012,body_error/.12,
                (q[7:]-reference)/.35,d/.7]
        sol=least_squares(residual,np.zeros(model.nv),bounds=(lo,hi),max_nfev=90)
        residual(sol.x);q=data.qpos.copy();p,r,v=place(q);floor=[a[:,2].min() for a in v]
        near=np.concatenate([a[a[:,2]<=.001,:2] for a in v]);margin=None
        if len(near)>=3:
            try:h=ConvexHull(near).equations
            except QhullError:pass
            else:margin=-1000*np.max(h[:,:2]@data.subtree_com[root,:2]+h[:,2])
        tilt=np.degrees(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))
        rows.append(dict(waypoint=t,left_floor_mm=1000*floor[0],right_floor_mm=1000*floor[1],head_floor_mm=1000*floor[2],
            margin_mm=margin,foot_error_mm=1000*np.linalg.norm(p[:2]-target_pos,axis=1).max(),tilt_deg=tilt,height_mm=q[2]*1000,
            max_joint_delta=float(np.abs(q[7:]-previous[7:]).max()),
            supported=int(margin is not None and margin>=0 and min(floor)>=-.0005)))
        poses.append(q)
    return rows,np.array(poses[::-1] if reverse else poses)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--clearance',action='store_true');parser.add_argument('--reverse',action='store_true');args=parser.parse_args()
    stem='clearance-waypoints' if args.clearance else 'support-waypoints'
    if args.reverse:stem='reverse-'+stem
    with (OUT/'upright-stance.csv').open() as f:cases=list(csv.DictReader(f))
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['neck_contact_full_route']
    src=checked(ROOT/n['collection'],n['collection_sha256']);col=json.loads(src.read_bytes())
    cfg=json.loads(checked(src.parent/'protocol.json',col['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    rows=[];paths={}
    with np.load(OUT/'upright-endpoints.npz') as ends:
        for role,br in col['branches'].items():
            piece=next(x for x in br['chunks'] if x['first']<=175<=x['last'])
            with np.load(checked(src.parent/role/piece['file'],piece['sha256'])) as z:
                for w in (223,428):
                    items=[r for r in cases if r['role']==role and r['world']==str(w) and int(r['eligible'])]
                    best=min(items,key=lambda r:(float(r['foot_shift_mm']),abs(float(r['tilt_deg']))))
                    key=role+str(w)+''.join(best[k] for k in ('adapt_height','adapt_pitch','adapt_roll'))+(best['mobile_foot'] or 'None')
                    start=z['qpos'][175-piece['first'],w].astype(float)
                    segment,poses=solve_path(model,data,start,ends[key],clearance=args.clearance,reverse=args.reverse);paths[role+str(w)]=poses
                    rows.extend([dict(role=role,world=w,**r) for r in segment])
                    print(role,w,sum(r['supported'] for r in segment),'of',len(segment),'supported',flush=True)
    with (OUT/(stem+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    np.savez_compressed(OUT/(stem+'.npz'),**paths)


if __name__=='__main__':main()
