"""Can a level torso and the standing neck pose fit above both existing sole anchors?"""
import csv
import json
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from check_getup_pivot_height import geometry
from review_getup_223_428_load_response import ROOT,checked

OUT=ROOT/'records/reports/getup-pivot-pressure-response'


def solve(model,data,q,addresses,normals,standing,nominal_height,adapt_height=False,adapt_pitch=False,adapt_roll=False,mobile_foot=None):
    foot=[model.geom('robot/'+s+'_foot_collision').id for s in ('left','right')]
    head=model.geom('robot/head_collision').id;root=model.body('robot/trunk_base').id
    leg=[*range(5),*range(9,14)]
    addr=np.array(addresses);joints=[model.joint('robot/'+s).id for s in
        ('left_hip_yaw','left_hip_roll','left_hip_pitch','left_knee','left_ankle','right_hip_yaw','right_hip_roll','right_hip_pitch','right_knee','right_ankle')]
    def local(g):
        m=model.geom_dataid[g];a=model.mesh_vertadr[m];return model.mesh_vert[a:a+model.mesh_vertnum[m]]
    mesh=[local(g) for g in foot]
    def cloud(i):
        return mesh[i]@data.geom_xmat[foot[i]].reshape(3,3).T+data.geom_xpos[foot[i]]
    data.qpos[:]=q;mujoco.mj_forward(model,data)
    rot=[data.geom_xmat[g].reshape(3,3).copy() for g in foot];goal=[];orientation=[]
    for j,g in enumerate(foot):
        verts=cloud(j);bottom=verts[:,2].min()
        ix=verts[:,2]<=bottom+.0003;anchor=verts[ix].mean(axis=0);n=rot[j]@normals[j]
        axis=np.cross(n,[0,0,1.]);mag=np.linalg.norm(axis)
        flat=Rotation.from_rotvec(np.arctan2(mag,n[2])*axis/max(mag,1e-12)).as_matrix()@rot[j]
        center=anchor-flat@mesh[j][ix].mean(axis=0)
        center[2]+=bottom-(mesh[j]@flat.T+center)[:,2].min()
        goal.append(center);orientation.append(flat)
    yaw=np.arctan2(data.xmat[root].reshape(3,3)[1,0],data.xmat[root].reshape(3,3)[0,0])
    bounds=model.jnt_range[joints].T
    lo=np.r_[q[:2]-.15,yaw-.7,bounds[0]];hi=np.r_[q[:2]+.15,yaw+.7,bounds[1]]
    if adapt_height:
        lo=np.r_[lo,nominal_height-.019];hi=np.r_[hi,nominal_height+.019]
    if adapt_pitch:
        lo=np.r_[lo,-np.deg2rad(14.)];hi=np.r_[hi,np.deg2rad(14.)]
    if adapt_roll:
        lo=np.r_[lo,-np.deg2rad(14.)];hi=np.r_[hi,np.deg2rad(14.)]
    if mobile_foot is not None:
        lo=np.r_[lo,-.01,-.01];hi=np.r_[hi,.01,.01]
    planned=[v@r.T+t for v,r,t in zip(mesh,orientation,goal)]
    h=ConvexHull(np.concatenate([v[v[:,2]<=v[:,2].min()+.001,:2] for v in planned])).equations
    def residual(x):
        pose=q.copy();pose[:3]=[*x[:2],x[13] if adapt_height else nominal_height];pose[3:7]=[np.cos(x[2]/2),0,0,np.sin(x[2]/2)]
        if adapt_pitch:
            quat=Rotation.from_euler('ZYX',[x[2],x[14],x[15] if adapt_roll else 0.]).as_quat()
            pose[3:7]=np.roll(quat,1)
        pose[addr]=standing;pose[addr[leg]]=x[3:13]
        data.qpos[:]=pose;mujoco.mj_forward(model,data)
        targets=np.array(goal);edges=h
        if mobile_foot is not None:
            targets[mobile_foot,:2]+=x[16:18]
            patches=[v[v[:,2]<=v[:,2].min()+.001,:2].copy() for v in planned]
            patches[mobile_foot]+=x[16:18]
            edges=ConvexHull(np.concatenate(patches)).equations
        xyz=(data.geom_xpos[foot]-targets).ravel()/.00025
        mats=data.geom_xmat[foot].reshape(2,3,3)
        ang=Rotation.from_matrix(mats@np.transpose(orientation,(0,2,1))).as_rotvec().ravel()/.003
        return np.r_[xyz,ang,.06*(x[3:13]-standing[leg]),
            (np.array([max(0.,np.max(edges[:,:2]@data.subtree_com[root,:2]+edges[:,2])+.006)])/.0004 if adapt_pitch else []),([max(0.,np.arccos(np.clip(np.cos(x[14])*np.cos(x[15]),-1,1))-np.deg2rad(14.))/.002] if adapt_roll else []),(x[16:18]/.01 if mobile_foot is not None else [])]
    results=[]
    for seed in (q[addr[leg]],standing[leg]):
        opt=least_squares(residual,np.clip(np.r_[q[:2],yaw,seed,([nominal_height] if adapt_height else []),([0.] if adapt_pitch else []),([0.] if adapt_roll else []),([0.,0.] if mobile_foot is not None else [])],lo+1e-7,hi-1e-7),bounds=(lo,hi),max_nfev=180)
        residual(opt.x)
        x=data.qpos.copy();clouds=[cloud(i) for i in range(2)]
        hull=ConvexHull(np.concatenate([v[v[:,2]<=v[:,2].min()+.001,:2] for v in clouds])).equations
        margin=-1000*np.max(hull[:,:2]@data.subtree_com[root,:2]+hull[:,2])
        adjusted=np.array(goal)
        if mobile_foot is not None:adjusted[mobile_foot,:2]+=opt.x[16:18]
        gap=1000*max(np.linalg.norm(data.geom_xpos[g]-t) for g,t in zip(foot,adjusted))
        rgap=max(np.rad2deg(Rotation.from_matrix(data.geom_xmat[g].reshape(3,3)@r.T).magnitude()) for g,r in zip(foot,orientation))
        headfloor=1000*(local(head)@data.geom_xmat[head].reshape(3,3).T+data.geom_xpos[head])[:,2].min()
        floor=1000*max(abs(v[:,2].min()) for v in clouds)
        tilt=np.degrees(np.arccos(np.clip(1-2*(x[4]**2+x[5]**2),-1,1)))
        feasible=tilt<=15 and gap<=.5 and rgap<=.5 and margin>=5 and headfloor>=2 and floor<=.5
        results.append((dict(eligible=int(feasible),foot_shift_mm=(1000*np.linalg.norm(opt.x[16:18]) if mobile_foot is not None else 0.),tilt_deg=tilt,foot_error_mm=gap,foot_angle_error_deg=rgap,
            margin_mm=margin,head_floor_mm=headfloor,foot_floor_abs_mm=floor,height_mm=1000*x[2]),x))
    return min(results,key=lambda pair:(-pair[0]['eligible'],pair[0]['foot_error_mm']))


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['neck_contact_full_route']
    path=checked(ROOT/node['collection'],node['collection_sha256']);col=json.loads(path.read_bytes())
    cfg=json.loads(checked(path.parent/'protocol.json',col['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    rows=[];arrays={}
    for role,br in col['branches'].items():
        c=next(r for r in br['chunks'] if r['first']<=175<=r['last'])
        with np.load(checked(path.parent/role/c['file'],c['sha256'])) as z:
            for w in (223,428):
                q=z['qpos'][175-c['first'],w].astype(float)
                for adapt,pitch,roll,move in ((False,False,False,None),(True,False,False,None),(True,True,False,None),(True,True,True,None),(True,True,True,0),(True,True,True,1)):
                    row,target=solve(model,data,q,col['qpos_joint_addresses'],np.array(cfg['left_hip']['pivot']['sole_normal_local']),
                        np.array(cfg['policy_home']['stand-and-base']),cfg['environment']['criteria']['nominal_height_m'],adapt_height=adapt,adapt_pitch=pitch,adapt_roll=roll,mobile_foot=move)
                    rows.append(dict(role=role,world=w,adapt_height=int(adapt),adapt_pitch=int(pitch),adapt_roll=int(roll),mobile_foot=move,**row));arrays[role+str(w)+str(int(adapt))+str(int(pitch))+str(int(roll))+str(move)]=target
    with (OUT/'upright-stance.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    np.savez_compressed(OUT/'upright-endpoints.npz',**arrays)
    print(rows)


if __name__=='__main__':main()
