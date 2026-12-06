"""Read native 2 ms poses and solved left-foot contacts around the first impact."""
import argparse
import csv
from pathlib import Path
import numpy as np
import mujoco as mj
from mjlab.scene import Scene
from analyze_getup_release_turn import read,sha,ROOT
from preflight_nominal_timestep_low_friction import configured


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--reverse',action='store_true',help='Read the subsequent negative-offset trial')
    args=parser.parse_args()
    node=read(ROOT/'project.json')['goal_execution']['getup_left_impact_observer_retry' if args.reverse else 'getup_neck_order']
    path=ROOT/node['collection']
    assert sha(path)==node['collection_sha256']
    collection=read(path)
    folder=path.parent
    protocol=read(folder/'protocol.json')
    model=Scene(configured(protocol).scene,device='cpu').compile()
    data=mj.MjData(model)
    foot=model.geom('robot/left_foot_collision').id
    mesh=model.geom_dataid[foot]
    start=model.mesh_vertadr[mesh]
    verts=model.mesh_vert[start:start+model.mesh_vertnum[mesh]].astype(float)
    floor=np.flatnonzero(model.geom_type==mj.mjtGeom.mjGEOM_PLANE).item()
    rows=[]
    for role,branch in collection['branches'].items():
        native=folder/role/'native-load-torque.npz'
        wrench=folder/role/'solved-wrench.npz'
        assert sha(native)==branch['native_sha256'] and sha(wrench)==branch['wrench_sha256']
        with np.load(native) as z,np.load(wrench) as w:
            mask=(z['control']>=100)&(z['control']<113)
            np.testing.assert_array_equal(z['control'][mask],w['control'])
            assert np.allclose(z['dt'][mask],.002)
            q=z['sample_qpos'][mask];v=z['sample_qvel'][mask]
            contacts=w['contacts']; normals=w['normal_n']; com=w['com']; axes=np.cross(w['rot'][...,2],[0.,0.,1.])
            axes/=np.linalg.norm(axes,axis=-1,keepdims=True)
            for scene in [297,798,677,344]:
                wi=list(w['worlds']).index(scene)
                ni=list(z['worlds']).index(scene)
                for i in range(1,len(q)):
                    # MuJoCo contacts use the geometry before integration; q[i-1] is the entry pose.
                    data.qpos[:]=q[i-1,ni]
                    data.qvel[:]=v[i-1,ni]
                    mj.mj_kinematics(model,data)
                    mj.mj_comPos(model,data)
                    world=verts@data.geom_xmat[foot].reshape(3,3).T+data.geom_xpos[foot]
                    low=world[world[:,2].argmin()]
                    jac=np.zeros((3,model.nv))
                    mj.mj_jac(model,data,jac,None,low,model.geom_bodyid[foot])
                    c=contacts[i,wi]
                    c=c[(c[:,0]==2)&(c[:,6]>0)]
                    force=c[:,4:7];rz=c[:,1:4]-com[i,wi]
                    fz=np.zeros_like(force)
                    fz[:,2]=force[:,2]
                    axis=axes[i,wi]
                    moment=lambda f: float(np.cross(rz,f).sum(0)@axis)
                    normal=float(fz.sum(0)[2])
                    assert abs(normal-normals[i,wi,2])<1e-4
                    mz=moment(fz)
                    shear=moment(force-fz)
                    torsion=float(c[:,7:].sum(0)@axis)
                    parts=jac[2]*data.qvel
                    components=dict(root_translation_vz=parts[:3].sum(),root_rotation_vz=parts[3:6].sum())
                    for joint in protocol['walking']['joint_names']:
                        components[joint+'_vz']=parts[model.jnt_dofadr[model.joint('robot/'+joint).id]]
                    np.testing.assert_allclose(sum(components.values()),parts.sum(),atol=1e-8)
                    rows.append(dict(**components,scene=scene,branch=role,solve_end_ms=2*(i+1),entry_gap_mm=1000*(low[2]-data.geom_xpos[floor,2]),
                        entry_vz_m_s=jac[2]@data.qvel,contacts=len(c),normal_N=normal,
                        vertical_arm_mm=1000*mz/normal if normal else None,vertical_moment_Nm=mz,
                        shear_moment_Nm=shear,contact_couple_Nm=torsion,total_moment_Nm=mz+shear+torsion))
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/('reverse.csv' if args.reverse else 'impact.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    main()
