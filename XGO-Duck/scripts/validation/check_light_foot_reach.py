"""Estimate linearized foot-placement authority at the first qualifying controller packet."""
import argparse
import csv
import mujoco
import numpy as np
from scipy.optimize import lsq_linear
from review_ground_reaction import ROOT, geometry, read
from review_path_window import OUT
from check_development_support_polygon import nearest_hull


def desired_translation(stance, sole, capture):
    # Scan the full feasible share in increments of 1/32; each tested endpoint is achievable geometrically.
    choices=[]
    for share in np.arange(1,33)/32:
        area=((1-share)*stance[:,None,:]+share*sole[None,:,:]).reshape(-1,2)
        delta=(capture-nearest_hull(area,capture))/share
        choices.append((np.linalg.norm(delta),share,delta))
    return min(choices,key=lambda r:r[0])


def solve_packet(model,data,g,joints,delta,target,low,high):
    jac=np.zeros((3,model.nv));rot=np.zeros_like(jac)
    mujoco.mj_jacGeom(model,data,jac,rot,g)
    dofs=model.jnt_dofadr[joints];q=data.qpos[model.jnt_qposadr[joints]]
    jac=jac[:,dofs];rot=rot[:,dofs]
    # Fit the horizontal displacement with vertical position and sole angular velocity held near zero.
    # A 40mm lever converts rotation to displacement; the last block regularizes nearly straight legs.
    design=np.vstack((jac,.04*rot,.002*np.eye(len(dofs))))
    goal=np.r_[delta,0.,np.zeros(3+len(dofs))]
    result=lsq_linear(design,goal,bounds=(low,high),tol=1e-10)
    if not result.success:raise ValueError(result.message)
    return jac@result.x,result.x


def main(partial):
    cfg=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/cfg["protocol"],cfg["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    d=mujoco.MjData(m);body=m.body("robot/trunk_base").id
    names=cfg["walking"]["joint_names"]
    limits=np.array(cfg["environment"]["joint_limits"])
    file=OUT/("light-foot-events-partial.csv" if partial else "light-foot-events.csv")
    with file.open() as f:data=list(csv.DictReader(f))
    rows=[]
    for receipt in sorted(OUT.glob("seed-*/receipt.json")):
        info=read(receipt);world=str(info["world"])
        for role in ("original-a","original-b"):
            by_ms={int(x["ms"]):x for x in data if x["world"]==world and x["role"]==role}
            hits=[]
            for ms,r in by_ms.items():
                if ms%20 or not all(t in by_ms and by_ms[t]["light_foot"]==r["light_foot"] and
                        float(by_ms[t]["both_projected_gap_mm"])>2 for t in range(ms-16,ms+1,4)):continue
                hits.append(ms)
            if not hits:continue
            with np.load(receipt.parent/(role+".npz")) as z:q=z["qpos"];targets=z["targets"]
            with np.load(receipt.parent/(role+"-ground.npz")) as z:v=z["qvel"];pts=z["points"];off=z["offsets"]
            for ms in hits:
                i=ms//4-1;si=0 if by_ms[ms]["light_foot"]=="left" else 1;side=("left","right")[si]
                d.qpos[:]=q[i];d.qvel[:]=v[i];mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
                g=m.geom("robot/"+side+"_foot_collision").id;mesh=m.geom_dataid[g];start=m.mesh_vertadr[mesh]
                xyz=m.mesh_vert[start:start+m.mesh_vertnum[mesh]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                sole=xyz[xyz[:,2]<=xyz[:,2].min()+.001,:2];frame=pts[off[i]:off[i+1]]
                stance=frame[frame[:,0]==3-si,1:3]
                c=d.subtree_com[body];capture=c[:2]+d.subtree_linvel[body,:2]*np.sqrt(c[2]/abs(m.opt.gravity[2]))
                distance,share,delta=desired_translation(stance,sole,capture)
                indices=[j for j,n in enumerate(names) if n.startswith(side+"_")]
                joints=np.array([m.joint("robot/"+names[j]).id for j in indices])
                prior=targets[ms//20-1,indices];nominal=targets[ms//20,indices]
                low=np.maximum(prior-.04,limits[indices,0])-nominal
                high=np.minimum(prior+.04,limits[indices,1])-nominal
                attained,change=solve_packet(m,d,g,joints,delta,nominal,low,high)
                unit=delta/distance
                rows.append(dict(world=world,role=role,ms=ms,swing=side,required_mm=1000*distance,
                    geometrical_swing_share=share,one_packet_along_mm=1000*(attained[:2]@unit),
                    one_packet_vertical_mm=1000*attained[2],largest_increment_rad=max(abs(change))))
    if rows:
        with (OUT/("light-foot-reach-partial.csv" if partial else "light-foot-reach.csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print([(r["world"],r["ms"],round(r["required_mm"],1),round(r["one_packet_along_mm"],2)) for r in rows if r["role"]=="original-a"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");main(p.parse_args().partial)
