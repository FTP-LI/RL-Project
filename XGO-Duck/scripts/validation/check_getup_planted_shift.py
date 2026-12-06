"""Solve a local posture change against frozen foot poses and check the result by forward kinematics."""
import argparse
import json
import numpy as np
import mujoco
from mjlab.scene import Scene
from scipy.optimize import least_squares,minimize,linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from preflight_nominal_timestep_low_friction import configured
from check_getup_35_transfer import ROOT,checked
from verify_getup_rebound import save

OUT=ROOT/'records/reports/getup-planted-shift'


def solve_posture(model,data,ref,addresses,normal_local,*,pivot,full_range,generate_path,turn_fraction=1.):
    root=model.body('robot/trunk_base').id
    ids=[model.geom('robot/'+name+'_collision').id for name in ['left_foot','right_foot','head']]
    meshes=[]
    for g in ids:
        m=model.geom_dataid[g];a=model.mesh_vertadr[m];meshes.append(model.mesh_vert[a:a+model.mesh_vertnum[m]].copy())
    def verts(i):
        g=ids[i]
        return meshes[i]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
    data.qpos[:]=ref;mujoco.mj_forward(model,data)
    start_pos=data.geom_xpos[ids[:2]].copy();start_mat=data.geom_xmat[ids[:2]].reshape(2,3,3).copy()
    com=data.subtree_com[root,:2].copy();v=[verts(i) for i in (0,1)]
    sole=np.concatenate([m[m[:,2]<=m[:,2].min()+.001,:2] for m in v])
    current_hull=ConvexHull(sole).equations
    pivot_local=[];target_rot=start_mat.copy();target_pos=start_pos.copy()
    if pivot:
        planned=[]
        for j,m in enumerate(v):
            n=start_mat[j]@normal_local[j]
            axis=np.cross(n,[0,0,1]);length=np.linalg.norm(axis)
            turn=Rotation.from_rotvec(axis/max(length,1e-12)*(turn_fraction*np.arctan2(length,n[2]))).as_matrix()
            target_rot[j]=turn@start_mat[j]
            low=m[:,2]<=m[:,2].min()+.0003
            local=meshes[j][low].mean(axis=0);pivot_local.append(local)
            ground=m[low].mean(axis=0)
            target_pos[j]=ground-target_rot[j]@local
            mv=meshes[j]@target_rot[j].T+target_pos[j]
            target_pos[j,2]+=m[:,2].min()-mv[:,2].min()
            mv=meshes[j]@target_rot[j].T+target_pos[j]
            planned.append(mv[mv[:,2]<=mv[:,2].min()+.001,:2])
        sole=np.concatenate(planned)
    h=ConvexHull(sole).equations
    def margin(x):return -np.max(h[:,:2]@x+h[:,2])
    # Work in millimetres around the current COM for well-conditioned half-spaces.
    rhs=-1000*(h[:,:2]@com+h[:,2])
    interior=linprog([0,0,-1],A_ub=np.column_stack((h[:,:2],np.ones(len(h)))),b_ub=rhs,
                     bounds=[(None,None),(None,None),(0,None)],method='highs')
    assert interior.success
    attainable=float(interior.x[2]);aim=min(6.,.8*attainable)
    target=minimize(lambda x:x@x,interior.x[:2],jac=lambda x:2*x,
        constraints=[dict(type='ineq',fun=lambda x:rhs-h[:,:2]@x-aim,jac=lambda x:-h[:,:2])],
        method='SLSQP',options={'ftol':1e-9})
    assert target.success or np.min(rhs-h[:,:2]@target.x-aim)>-1e-6,target.message
    goal=com+target.x/1000
    start_head=verts(2)[:,2].min()
    def residual(d):
        q=ref.copy();mujoco.mj_integratePos(model,q,d,1.)
        data.qpos[:]=q;mujoco.mj_forward(model,data)
        feet_err=(data.geom_xpos[ids[:2]]-target_pos).ravel()/.0002
        rot=data.geom_xmat[ids[:2]].reshape(2,3,3)
        rot_err=Rotation.from_matrix(rot@target_rot.transpose(0,2,1)).as_rotvec().ravel()/.003
        head_err=min(0.,verts(2)[:,2].min()-start_head-.003)/.0005
        return np.r_[feet_err,rot_err,(data.subtree_com[root,:2]-goal)/.0008,head_err,.35*d/.2]
    bound=np.full(model.nv,np.pi if full_range else .35);bound[:3]=.10 if full_range else .06
    if full_range:bound[3:6]=1.2
    lo,hi=-bound,bound.copy()
    for j in range(1,model.njnt):
        dof=model.jnt_dofadr[j];addr=model.jnt_qposadr[j]
        if model.jnt_limited[j]:
            lim=model.jnt_range[j]-ref[addr]
            lo[dof]=max(lo[dof],min(lim[0],-.00001));hi[dof]=min(hi[dof],max(lim[1],.00001))
    opt=least_squares(residual,np.zeros(model.nv),bounds=(lo,hi),max_nfev=100)
    residual(opt.x);q=data.qpos.copy();endcom=data.subtree_com[root,:2]
    foot_gap=np.linalg.norm(data.geom_xpos[ids[:2]]-target_pos,axis=1).max()*1000
    rotation_gap=np.degrees(np.linalg.norm(Rotation.from_matrix(data.geom_xmat[ids[:2]].reshape(2,3,3)@target_rot.transpose(0,2,1)).as_rotvec(),axis=1).max())
    final_foot=[verts(j) for j in (0,1)]
    final_h=ConvexHull(np.concatenate([m[m[:,2]<=m[:,2].min()+.001,:2] for m in final_foot])).equations
    measured_margin=-1000*np.max(final_h[:,:2]@endcom+final_h[:,2])
    row=dict(max_possible_margin_mm=attainable,target_margin_mm=aim,initial_margin_mm=-1000*np.max(current_hull[:,:2]@com+current_hull[:,2]),final_margin_mm=measured_margin,
        head_rise_mm=1000*(verts(2)[:,2].min()-start_head),foot_target_error_mm=foot_gap,foot_orientation_error_deg=rotation_gap,
        peak_joint_change_rad=np.max(abs(q[addresses]-ref[addresses])),solver_success=int(opt.success))
    row['geometry_pass']=int(row['final_margin_mm']>=5 and row['head_rise_mm']>=2 and foot_gap<=.5 and rotation_gap<=.5)
    changes=q[addresses]-ref[addresses];local_rows=[];poses=None
    if generate_path and row['geometry_pass']:
        end_rot=target_rot.copy();end_goal=goal.copy();angle=Rotation.from_matrix(end_rot@start_mat.transpose(0,2,1)).as_rotvec()
        seed=np.zeros(model.nv);poses=[ref.copy()];local_rows=[]
        base_height=start_head
        for t in range(1,26):
            f=t/25
            target_rot=Rotation.from_rotvec(angle*f).as_matrix()@start_mat
            for j in range(2):
                pt=start_pos[j]+start_mat[j]@pivot_local[j]
                target_pos[j]=pt-target_rot[j]@pivot_local[j]
                mv=meshes[j]@target_rot[j].T+target_pos[j]
                target_pos[j,2]+=v[j][:,2].min()-mv[:,2].min()
            goal=com+(end_goal-com)*f
            start_head=base_height-.003*(1-f)
            sol=least_squares(residual,seed,bounds=(lo,hi),max_nfev=100)
            seed=sol.x.copy();residual(seed)
            feet_error=1000*np.max(np.linalg.norm(data.geom_xpos[ids[:2]]-target_pos,axis=1))
            floor_delta=1000*max(abs(verts(j)[:,2].min()-v[j][:,2].min()) for j in range(2))
            head_delta=1000*(verts(2)[:,2].min()-base_height)
            dq=np.max(abs(data.qpos[addresses]-poses[-1][addresses]))
            poses.append(data.qpos.copy())
            local_rows.append(dict(waypoint=t,foot_position_error_mm=feet_error,
                foot_floor_delta_mm=floor_delta,head_height_change_mm=head_delta,max_joint_step_rad=dq))
        # Keep the longest required joint move under the existing 2 rad/s target-rate ceiling.
        duration=max(2.,25*max(r['max_joint_step_rad'] for r in local_rows)/2)
        for r in local_rows:r['minimum_path_seconds']=duration
    return row,changes,local_rows,np.array(poses) if poses is not None else None


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--pivot",action="store_true")
    parser.add_argument('--path',action='store_true',help='Validate sequential pivot waypoints from the saved physical posture')
    parser.add_argument("--full-range",action="store_true",help="Allow a sequence of bounded motions to use the full joint envelope")
    args=parser.parse_args();pivot=args.pivot
    if args.full_range and not pivot:parser.error("--full-range requires --pivot")
    if args.path and not args.full_range:parser.error('--path requires --full-range')
    OUT.mkdir(exist_ok=True)
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_paired_route']
    p=checked(ROOT/n['collection'],n['collection_sha256']);raw=json.loads(p.read_bytes())
    cfg=json.loads((p.parent/'protocol.json').read_bytes())
    model=Scene(configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    ids=[model.geom('robot/'+name+'_collision').id for name in ('left_foot','right_foot')]
    br=raw['branches']['release-command'];sub=p.parent/'release-command'
    first,last=br['chunks'][0],br['chunks'][-1]
    with np.load(checked(sub/last['file'],last['sha256'])) as z:passed=z['roll_phase'][-1]==1
    with np.load(checked(sub/first['file'],first['sha256'])) as z:
        i=74;assert z['control'][i]==175
        states=z['qpos'][i].astype(float);quat=z['quaternion'][i];feet=z['original_feet'][i];head=z['head_contact'][i]
    tilt=np.degrees(np.arccos(np.clip(1-2*(quat[:,1]**2+quat[:,2]**2),-1,1)))
    gate=(tilt>=25)&feet.all(-1)&head
    selected=np.flatnonzero(gate);summary=[];targets=[];pathrows=[];pathdata={}
    refworld=int(np.flatnonzero(passed&(tilt<2)&feet.all(-1)&~head)[0])
    data.qpos[:]=states[refworld];mujoco.mj_forward(model,data)
    normal_local=[data.geom_xmat[g].reshape(3,3)[2].copy() for g in ids[:2]]
    names=cfg['walking']['joint_names'];addresses=raw['qpos_joint_addresses']
    for w in selected:
        row,changes,steps,path=solve_posture(model,data,states[w],addresses,normal_local,pivot=pivot,full_range=args.full_range,generate_path=args.path)
        summary.append(dict(scene=w,reference_standing_scene=refworld,entered=int(passed[w]),**row))
        targets.append(dict(scene=w,**dict(zip(names,changes))))
        pathrows.extend(dict(scene=w,**r) for r in steps)
        if path is not None:pathdata[str(w)]=path
    if args.full_range:
        (OUT/'sole-reference.json').write_text(json.dumps(dict(source_collection=n['collection_sha256'],scene=refworld,
            release_ms=1500,normal_local=[v.tolist() for v in normal_local]),indent=2))
    if args.path:
        save(OUT,'waypoint-checks.csv',pathrows)
        np.savez_compressed(OUT/'waypoint-poses.npz',**pathdata)
    prefix='full-pivot-' if args.full_range else 'pivot-' if pivot else ''
    save(OUT,prefix+'posture-fit.csv',summary);save(OUT,prefix+'joint-changes.csv',targets)
    print('triggered',len(selected),'originally passed',int(passed[selected].sum()),'missed',int((~gate&~passed).sum()),'geometrically feasible',sum(r['geometry_pass'] for r in summary))


if __name__=='__main__':main()
