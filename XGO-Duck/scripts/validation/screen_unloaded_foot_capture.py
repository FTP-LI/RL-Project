"""Look for a light foot while the measured capture point is outside the planted foot's loaded patch."""
import argparse
import csv
import mujoco
import numpy as np
from review_ground_reaction import ROOT, geometry, read
from review_path_window import OUT
from check_development_support_polygon import nearest_hull


def screen(path, role, model):
    with np.load(path.parent/(role+".npz")) as z:
        q=z["qpos"];a=z["measurements"]
    with np.load(path.parent/(role+"-ground.npz")) as z:
        v=z["qvel"];offsets=z["offsets"];points=z["points"]
        np.testing.assert_array_equal(z["control"],a[:,0])
    d=mujoco.MjData(model);root=model.body("robot/trunk_base").id
    sides=("left","right");geoms=[model.geom("robot/"+s+"_foot_collision").id for s in sides]
    records=[]
    for j in range(min(len(q),250)):
        if a[j,2]>.01 or abs(a[j,5]-.139158)>.02 or a[j,6]>15:continue
        loads=a[j,3:5];other=int(np.argmin(loads));stance=1-other
        if loads[other]>=.10 or loads[stance]<.10:continue
        pts=points[offsets[j]:offsets[j+1]]
        stance_pts=pts[pts[:,0]==2+stance,1:3]
        if not len(stance_pts):continue
        d.qpos[:]=q[j];d.qvel[:]=v[j];mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
        com=d.subtree_com[root];horizontal=d.subtree_linvel[root,:2]
        capture=com[:2]+horizontal*np.sqrt(com[2]/abs(model.opt.gravity[2]))
        error=capture-nearest_hull(stance_pts,capture)
        gap=np.linalg.norm(error)
        if gap<=.002:continue
        axis=d.xmat[root].reshape(3,3)[:2,0].copy();axis/=np.linalg.norm(axis)
        lateral=np.array([-axis[1],axis[0]])
        # A foot already on the ground can have <10% load; preserve the distinction for a placement controller.
        g=geoms[other];mesh=model.geom_dataid[g];start=model.mesh_vertadr[mesh]
        vertices=model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
        sole=vertices@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
        floor_z=sole[:,2].min()
        low=sole[sole[:,2]<=floor_z+.001,:2]
        # Keep the current foot attitude and project its bottom millimetre onto the ground.
        available=np.concatenate((stance_pts,low))
        two_gap=capture-nearest_hull(available,capture)
        projected=1000*two_gap
        foot_gap=1000*np.linalg.norm(capture-nearest_hull(low,capture))
        vel=mujoco.mj_objectVelocity
        spatial=np.empty(6)
        vel(model,d,mujoco.mjtObj.mjOBJ_GEOM,g,spatial,0)
        records.append(dict(world=read_id(path),role=role,ms=4*(j+1),light_foot=sides[other],light_bw=loads[other],
            planted_bw=loads[stance],head_bw=a[j,2],tilt_deg=a[j,6],capture_gap_mm=gap*1000,
            shortage_forward_mm=1000*(error@axis),shortage_lateral_mm=1000*(error@lateral),
            both_projected_gap_mm=np.linalg.norm(projected),both_forward_mm=projected@axis,both_lateral_mm=projected@lateral,
            light_patch_distance_mm=foot_gap,light_geom_vertical_m_s=spatial[5],light_foot_lowest_mm=floor_z*1000))
    return records


def read_id(path):
    return int(path.parent.name.split("-")[-1])


def main(partial):
    cfg=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    model=geometry.Scene(geometry.configured(read(ROOT/cfg["protocol"],cfg["protocol_sha256"])).scene,device="cpu").compile()
    cases=sorted(OUT.glob("seed-*/receipt.json"))
    if not partial and len(cases)!=6:raise ValueError("Expected six cases")
    rows=[];summary=[]
    for path in cases:
        for role in ("original-a","original-b","path-window"):
            values=screen(path,role,model);rows.extend(values)
            intervals=[]
            for row in values:
                if intervals and row["ms"]==intervals[-1][-1]["ms"]+4 and row["light_foot"]==intervals[-1][-1]["light_foot"]:
                    intervals[-1].append(row)
                else:intervals.append([row])
            longest=max(intervals,key=len,default=[])
            summary.append(dict(world=read_id(path),role=role,frames=len(values),longest_ms=len(longest)*4,
                longest_first_ms=longest[0]["ms"] if longest else "",light_foot=longest[0]["light_foot"] if longest else "",
                actually_clear_frames=sum(r["light_foot_lowest_mm"]>1 for r in longest)))
    for name,data in (("light-foot-events",rows),("light-foot-windows",summary)):
        if data:
            with (OUT/(name+("-partial" if partial else "")+".csv")).open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");main(p.parse_args().partial)
