"""Evaluate recorded poses with the frozen scene, without adding physics steps."""
import mujoco
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from analyze_walk_speed_tracking import ROOT,read,digest,table
import numpy as np
def main():
    cfg=read(ROOT/"configs/experiments/walk_speed_route.json")
    spec=read(ROOT/"configs/experiments/roll_landing_196.json")
    out=ROOT/"records/reports/roll-landing-196"
    model=Scene(configured(cfg).scene,device="cpu").compile()
    d=mujoco.MjData(model);jaw=model.body('robot/jaw_soft').id
    floor=int(np.flatnonzero(model.geom_type==mujoco.mjtGeom.mjGEOM_PLANE).item())
    feet=[model.geom("robot/"+s+"_foot_collision").id for s in ("left","right")]
    def geom(q):
        d.qpos[:]=q
        mujoco.mj_forward(model,d)
        return [d.xpos[jaw,2],*[mujoco.mj_geomDistance(model,d,floor,i,.2,None) for i in feet]]
    rows=[];poses={}
    for arm in ("original-a","original-b","candidate-a","candidate-b"):
        folder=ROOT/"records/evaluations/roll-contact-775"/arm/"selected-first/entry"
        file=folder/"window.npz"
        assert digest(file)==read(out.parent/"roll-contact-775/decision.json")["files"][arm]["window.npz"]
        with np.load(file) as f:
            poses[arm]=f["qpos"][:,196]
            for k in range(640,671):
                i=k-601;q=poses[arm][i];z,l,r=geom(q)
                vel=f["qvel"][i,196,3:6];feet_on=f["feet"][i,196]
                if arm=="candidate-b" and k==660:
                    print("axes",[d.xaxis[1+j].tolist() for j in (4,13,5)])
                rows.append(dict(arm=arm,k=k,head_mm=z*1000,left_gap_mm=l*1000,right_gap_mm=r*1000,
                    left=int(feet_on[0]),right=int(feet_on[1]),pitch_rate=vel[1],omega=np.linalg.norm(vel),
                    angle=f['angle'][i,196],weighted=f['weighted'][i,196],ankle=q[20],target=f["actual"][i,196,13],neck=q[12]))
    guard=out.parent/"roll-contact-775/guard.npz"
    assert digest(guard)==spec["prior_guard"]
    with np.load(guard) as f:
        q=f["qpos"][0];poses["stop"]=q
        z,l,r=geom(q)
        print("protected xyz",d.xpos[jaw])
        v=f["angular_velocity"][0]
        rows.append(dict(arm="candidate-b",k=700,head_mm=z*1000,left_gap_mm=l*1000,right_gap_mm=r*1000,left=1,right=0,pitch_rate=v[1],omega=np.linalg.norm(v),ankle=q[20],neck=q[12]))
    table(out/"archived.csv",rows)
    np.savez_compressed(out/"archived-poses.npz",**poses)
if __name__=="__main__":main()
