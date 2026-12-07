"""Inspect the last saved states before the live-route stop; the guard did not record the offending world."""
import csv
import json
from pathlib import Path
import mujoco
import numpy as np
from render_getup_self_contact_physical import configured,Scene
from trace_full_route_admission import checked,table


def main():
    root=Path.cwd()
    stage="live-first-support-full-route"
    out=root/"records/reports"/stage;src=root/"records/evaluations"/stage
    cfg=json.loads((src/"protocol.json").read_bytes());run=json.loads((src/"collection.json").read_bytes())
    assert run["status"]=="review-required" and "head-penetration-exceeded" in run["reason"]
    role="selected-first";branch=run["branches"][role]
    saved=branch["chunks"][-1]
    assert saved["last"]==709 and run["controls"]==710
    file=src/role/saved["file"];checked(file,saved["sha256"])
    admission=next(b for b in branch["chunks"] if b["first"]<=600<=b["last"])
    pf=src/role/admission["file"];checked(pf,admission["sha256"])
    with np.load(pf) as z:
        ix=600-admission["first"];entered=(z["mode"][ix]==1)&(z["roll_phase"][ix]==1)
    model=Scene(configured(cfg).scene,device="cpu").compile();data=mujoco.MjData(model)
    geom=model.geom("robot/head_collision").id;floor=np.flatnonzero(model.geom_type==mujoco.mjtGeom.mjGEOM_PLANE).item()
    assert model.geom_type[geom]==mujoco.mjtGeom.mjGEOM_MESH
    mesh=model.geom_dataid[geom];start=model.mesh_vertadr[mesh];vertices=model.mesh_vert[start:start+model.mesh_vertnum[mesh]].astype(float)
    jac=np.zeros((3,model.nv));fields=[]
    with np.load(file) as z:
        q=z["qpos"];v=z["qvel"];active=z["active"]&entered[None,:];depth=1000*z["head_penetration_m"];ticks=z["control"]
    for ix,k in enumerate(ticks):
        for w in np.flatnonzero(active[ix]):
            data.qpos[:]=q[ix,w];data.qvel[:]=v[ix,w]
            mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
            R=data.geom_xmat[geom].reshape(3,3);point=data.geom_xpos[geom]+R@vertices[np.argmin(vertices@R[2])]
            free=1000*(point[2]-data.geom_xpos[floor,2]);mujoco.mj_jac(model,data,jac,None,point,model.geom_bodyid[geom])
            vz=1000*(jac[2]@data.qvel)
            fields.append(dict(control=int(k),world=int(w),native_depth_mm=float(depth[ix,w]),head_mesh_clearance_mm=free,
                               mesh_velocity_mm_s=vz,constant_velocity_next_clearance_mm=free+.02*vz))
    last=[r for r in fields if r["control"]==709]
    candidates=sorted(last,key=lambda r:r["constant_velocity_next_clearance_mm"])[:12]
    table(out/"last-state-approach.csv",candidates)
    check=[]
    for i,k in enumerate(ticks[:-1]):
        vals=[r for r in fields if r["control"]==k]
        key=min(vals,key=lambda r:r["constant_velocity_next_clearance_mm"])
        check.append(dict(control=int(k),world=key["world"],forecast_clearance_mm=key["constant_velocity_next_clearance_mm"],
                          actual_next_native_depth_mm=float(depth[i+1,key["world"]]),max_actual_next_guarded_depth_mm=float(np.max(depth[i+1,active[i+1]]))))
    table(out/"approach-backcheck.csv",check)
    result=dict(last_saved_control=709,stop_control=710,entered_roll=int(entered.sum()),eligible_last=int(active[-1].sum()),
                largest_saved_native_depth_mm=float(depth[-1,active[-1]].max()),guard_limit_mm=1000*cfg["roll_route"]["roll"]["criteria"]["head_penetration_max_m"],
                world_at_stop=None,forecast_below_floor_by_5mm=int(sum(r["constant_velocity_next_clearance_mm"]< -5 for r in last)))
    (out/"stop-evidence.json").write_text(json.dumps(result,indent=2))
    print(result,candidates[:2])


if __name__=="__main__":main()
