"""Test within-foot authority on the archived active two-axis requests using their actual contact points and load splits."""
import csv,json
import numpy as np
import mujoco
from screen_training_support_edge import ROOT,read,geometry
from mjlab_microduck.robot import xgoduck_constants
from getup_contact_patch_geometry import within_foot_displacements

OUT=ROOT/"records/reports/getup-pressure-planar"


def main():
    cfgref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"];cfg=read(ROOT/cfgref["protocol"],cfgref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(m);root=m.body("robot/trunk_base").id
    names=cfg["walking"]["joint_names"];ix=[m.jnt_dofadr[m.joint("robot/"+n).id] for n in names]
    bodies=[m.geom_bodyid[m.geom("robot/"+s+"_foot_collision").id] for s in ("left","right")]
    pars=json.loads(xgoduck_constants._HLS1910_JSON.read_bytes())
    slope=pars["kt"]/pars["R"]*7.4*xgoduck_constants.actuators.kp_fw*.166*pars["error_gain_ratio"]
    weight=m.body_subtreemass[root]*abs(m.opt.gravity[2]);rows=[]
    for p in sorted(OUT.glob("seed-*/receipt.json")):
        info=read(p);case=p.parent;k=info["fork_control"]
        with np.load(case/"planar-pressure-share.npz") as z:a=z["measurements"];q=z["qpos"];ch=z["changes"]
        if not len(ch):continue
        with np.load(case/"planar-pressure-share-solved-points.npz") as z:data=z["points"];off=z["offsets"]
        first=int(np.flatnonzero(a[:,0]==k)[0])
        for cmd,_,sid,shift,_,_ in ch:
            j=int(cmd-k)*5-1;i=first+j;pts=np.load(case/"fork-points.npy") if j<0 else data[off[j]:off[j+1]]
            feet=[pts[pts[:,0]==x] for x in (2,3)]
            centers=np.array([np.average(f[:,1:4],weights=f[:,4],axis=0) for f in feet])
            bw=np.array([f[:,4].sum() for f in feet],float);bw[int(sid)]+=shift;bw[1-int(sid)]-=shift
            d.qpos[:]=q[i];mujoco.mj_differentiatePos(m,d.qvel,.004,q[i-1],q[i]);mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
            c=d.subtree_com[root];xc=c[:2]+d.subtree_linvel[root,:2]*np.sqrt(c[2]/abs(m.opt.gravity[2]))
            motion=within_foot_displacements(pts,centers,bw,xc);before=np.average(centers[:,:2],weights=bw,axis=0)
            after=before+np.average(motion,weights=bw,axis=0)
            torque=np.zeros(m.nv);jac=np.zeros((3,m.nv))
            for side in (0,1):
                pos=centers[side].copy();mujoco.mj_jac(m,d,jac,None,pos,bodies[side]);prior=jac[2].copy()
                pos[:2]+=motion[side];mujoco.mj_jac(m,d,jac,None,pos,bodies[side])
                torque-=weight*bw[side]*(jac[2]-prior)
            angle=torque[ix]/slope
            rows.append(dict(seed=info["seed"],world=info["world"],control=int(cmd),before_mm=1000*np.linalg.norm(xc-before),
                within_foot_mm=1000*np.linalg.norm(xc-after),left_move_mm=1000*np.linalg.norm(motion[0]),
                right_move_mm=1000*np.linalg.norm(motion[1]),maximum_extra_before_limits_rad=max(abs(angle))))
    with (OUT/"within-foot-command-screen.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print([r for j,r in enumerate(rows) if j==0 or rows[j-1]["world"]!=r["world"]])


if __name__=="__main__":main()
