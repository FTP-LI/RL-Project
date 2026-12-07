"""Net contact impulses at first head-free support, from whole-robot momentum on two archived seeds."""
import csv
import mujoco
import numpy as np
from screen_training_support_edge import ROOT,BANK,OUT,geometry,read


def main():
    ref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/ref["protocol"],ref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    d=mujoco.MjData(m);body=m.body("robot/trunk_base").id;mass=m.body_subtreemass[body]
    rows=[]
    with (BANK/"coverage.csv").open() as f:cases=list(csv.DictReader(f))
    for case in cases:
        seed,world=case["seed"],case["world"]
        with np.load(BANK/f"seed-{seed}"/f"world-{world}.npz") as trace:
            q=trace["qpos"];a=trace["measurements"]
        supported=(a[:,0]>=300)&(a[:,3]<=.01)&(a[:,4:6].min(axis=1)>=.10)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)
        ends=np.flatnonzero(np.convolve(supported.astype(int),np.ones(5,int),"valid")==5)+4
        if not len(ends):continue
        first=ends[0]
        for j in (0,*range(-50,0,5),5,10,15,20,25,50):
            i=first+j
            d.qpos[:]=q[i]
            mujoco.mj_differentiatePos(m,d.qvel,.004,q[i-1],q[i])
            mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
            if j==0:
                direction=d.xmat[body].reshape(3,3)[:,0].copy()
                direction[2]=0;direction/=np.linalg.norm(direction)
                side=np.cross([0.,0.,1.],direction)
            velocity=float(d.subtree_linvel[body]@direction)
            angular=float(d.subtree_angmom[body]@side)
            if j==0:v0,h0=velocity,angular
            interval=a[min(first,i):max(first,i)+1]
            rows.append(dict(seed=seed,world=world,terminal_slow_ms=case["slow_support_ms"],
                ms=j*4,head_free_interval=int(np.all(interval[:,3]<=.01)),
                double_loaded_interval=int(np.all(interval[:,4:6]>=.10)),
                forward_speed_m_s=velocity,pitch_momentum_kg_m2_s=angular,
                horizontal_impulse_Ns=mass*(velocity-v0),pitch_impulse_Nms=angular-h0,
                tilt_deg=a[i,7]))
    rows.sort(key=lambda r:(r["seed"],int(r["world"]),r["ms"]))
    target=OUT/"first-support-impulses.csv"
    with target.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for ms in (0,40,100,200):
        for success in (True,False):
            kept=[r for r in rows if r["ms"]==ms and (int(r["terminal_slow_ms"])>=500)==success]
            print(ms,success,len(kept),sum(r["head_free_interval"] for r in kept),
                  [round(float(np.median([r[k] for r in kept])),6) for k in ("forward_speed_m_s","pitch_momentum_kg_m2_s","horizontal_impulse_Ns","pitch_impulse_Nms")])


if __name__=="__main__":main()
