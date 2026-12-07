"""Recompute feasible vertical load transfer and admissible joint offsets at real 20ms decision points."""
import argparse,csv,json
import mujoco
import numpy as np
from screen_training_support_edge import ROOT,geometry,read
from mjlab_microduck.robot import xgoduck_constants

OUT=ROOT/"records/reports/getup-loaded-contact-motion"


def main(partial=False):
    ref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/ref["protocol"],ref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(m)
    names=cfg["walking"]["joint_names"];dofs=[m.jnt_dofadr[m.joint("robot/"+n).id] for n in names]
    limits=np.asarray(cfg["environment"]["joint_limits"]);root=m.body("robot/trunk_base").id
    foot=[m.geom_bodyid[m.geom("robot/"+s+"_foot_collision").id] for s in ("left","right")]
    weight=m.body_subtreemass[root]*abs(m.opt.gravity[2])
    pars=json.loads(xgoduck_constants._HLS1910_JSON.read_bytes())
    # Nominal unsaturated target-to-torque slope at 7.4 V; subsequent motor tracking is a separate physical test.
    slope=pars["kt"]/pars["R"]*7.4*xgoduck_constants.actuators.kp_fw*.166*pars["error_gain_ratio"]
    cases=sorted(OUT.glob("original-*/seed-*/receipt.json"))
    if not partial:assert len(cases)==8
    rows=[];ledger=[]
    for p in cases:
        role=p.parent.parent.name;info=read(p)
        with np.load(p.parent/"transfer.npz") as z:
            a=z["measurements"];q=z["qpos"];clock=z["control"];prior=z["previous"];targets=z["delivered"]
        with np.load(p.parent/"solved-points.npz") as z:offset=z["offsets"];pts=z["points"];controls=z["control"]
        good=(a[:,0]>=300)&(a[:,3]<=.01)&(a[:,4:6].min(1)>=.1)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)
        anchors=np.flatnonzero(np.convolve(good.astype(int),np.ones(5,int),"valid")==5)+4
        idx=np.flatnonzero(a[:,0]>=300);np.testing.assert_array_equal(controls,a[idx,0])
        first_actual=None;hits=0;streak=0;last=None
        if len(anchors):
            start=anchors[0]
            for i in range(start,min(start+251,len(q)-1)):
                if a[i,3]>.01:break
                if a[i,0]==a[i+1,0]:continue
                k=int(a[i+1,0]);h=i-idx[0];pf=pts[offset[h]:offset[h+1]]
                centers=[];loads=[]
                for kind in (2,3):
                    ps=pf[pf[:,0]==kind];bw=float(ps[:,4].sum())
                    if bw>=.10:centers.append(np.average(ps[:,1:4],weights=ps[:,4],axis=0))
                    loads.append(bw)
                if len(centers)!=2:streak=0;continue
                d.qpos[:]=q[i];mujoco.mj_differentiatePos(m,d.qvel,.004,q[i-1],q[i])
                mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
                axis=d.xmat[root].reshape(3,3)[:,0].copy();axis[2]=0;axis/=np.linalg.norm(axis)
                c=d.subtree_com[root];v=d.subtree_linvel[root]@axis
                point=c@axis+v*np.sqrt(c[2]/abs(m.opt.gravity[2]));x=np.asarray(centers)@axis
                front=int(np.argmax(x));rear=1-front;delta=point-np.average(x,weights=loads)
                possible=v>0 and delta>.002 and x[front]>=point and info["standing_control"] is not None and k>=info["standing_control"]
                streak=(streak+1 if front==last else 1) if possible else 0;last=front
                if streak<2:continue
                hits+=1
                shift_bw=sum(loads)*delta/(x[front]-x[rear]);assert 0<shift_bw<=loads[rear]+1e-6
                torque=np.zeros(m.nv);jac=np.zeros((3,m.nv))
                for side in (0,1):
                    mujoco.mj_jac(m,d,jac,None,centers[side],foot[side])
                    torque+=(-1 if side==front else 1)*shift_bw*weight*jac[2]
                j=int(np.flatnonzero(clock==k)[0]);base=targets[j];prev=prior[j]
                command=np.clip(base+torque[dofs]/slope,np.maximum(limits[:,0],prev-.04),np.minimum(limits[:,1],prev+.04))
                diff=command-base
                if max(abs(diff))>3e-5 and first_actual is None:first_actual=k
                rows.append(dict(seed=info["seed"],world=info["world"],role=role,control=k,front=("left","right")[front],
                    estimated_transfer_bw=shift_bw,torque_slope_nm_rad=slope,largest_joint=names[int(np.argmax(abs(diff)))],
                    max_target_delta_rad=float(max(abs(diff)))))
        ledger.append(dict(seed=info["seed"],world=info["world"],role=role,eligible_packets=hits,first_admissible=first_actual))
    for fn,records in (("admissible-pressure-commands",rows),("pressure-command-coverage",ledger)):
        if records:
            with (OUT/(fn+("-partial" if partial else "")+".csv")).open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    print(ledger)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");main(p.parse_args().partial)
