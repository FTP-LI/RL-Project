"""Compare measured joint shape to planned, delivered and standing-network shapes in the same floating-base pose."""
import csv
import numpy as np
import mujoco
from screen_training_support_edge import ROOT,geometry,read,ForwardSupportFeedback
from check_development_support_polygon import nearest_hull

OUT=ROOT/"records/reports/getup-loaded-contact-motion"


def main():
    cfgref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/cfgref["protocol"],cfgref["protocol_sha256"]);m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"];addr=np.array([m.jnt_qposadr[m.joint("robot/"+n).id] for n in names])
    kin=ForwardSupportFeedback(m,addr,names);d=kin.data;rows=[]
    for note in sorted(OUT.glob("original-*/seed-*/receipt.json")):
        rec=read(note);k0=rec["standing_control"]
        with np.load(note.parent/"transfer.npz") as z:
            a=z["measurements"];q=z["qpos"];clock=z["control"];alpha=z["alpha"];planned=z["path_requested"];sent=z["delivered"];leg=z["actor_destination"];internal=z["clock"]
        for offs in range(-15,26):
            k=k0+offs;j=int(np.flatnonzero(clock==k)[0]);i=int(np.flatnonzero(a[:,0]==k)[0])-1
            if not min(a[i,4:6])>=.10 or a[i,3]>.01:continue
            d.qpos[:]=q[i];mujoco.mj_differentiatePos(m,d.qvel,.004,q[i-1],q[i]);mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
            f=d.xmat[kin.root].reshape(3,3)[:,0].copy();f[2]=0;f/=np.linalg.norm(f)
            axes=np.stack((f,np.cross([0.,0.,1.],f)))
            velocity=axes@d.subtree_linvel[kin.root]
            for mode,joints in (("measured",q[i,addr]),("path",planned[j]),("delivered",sent[j]),("standing",leg[j])):
                if mode=="standing" and alpha[j]==0:continue
                d.qpos[:]=q[i];d.qpos[addr]=joints;mujoco.mj_forward(m,d)
                c=d.subtree_com[kin.root];point=velocity*np.sqrt(c[2]/abs(m.opt.gravity[2]));points=[]
                for geom,mesh in zip(kin.geoms,kin.vertices):
                    xyz=mesh@d.geom_xmat[geom].reshape(3,3).T+d.geom_xpos[geom]
                    # Use each sole's lowest band. This compares orientations, without assuming both hypothetical feet really touch.
                    points.extend((xyz[xyz[:,2]<=xyz[:,2].min()+.001]-c)@axes.T)
                hull=np.asarray(points);near=nearest_hull(hull,point)
                rows.append(dict(role=note.parent.parent.name,seed=rec["seed"],world=rec["world"],control=k,
                    ms_from_standing=20*offs,path_clock=internal[j],actor_fraction=alpha[j],shape=mode,
                    forward_reserve_mm=1000*(hull[:,0].max()-point[0]),polygon_gap_mm=1000*np.linalg.norm(near-point),
                    target_measured_rms_rad=float(np.sqrt(np.mean((joints-q[i,addr])**2)))))
    with (OUT/"same-base-target-shapes.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(len(rows),"measured or hypothetical joint configurations")


if __name__=="__main__":main()
