"""Plan an offline supported recovery from a measured pose and its solved floor loads."""
import numpy as np
import mujoco

import finish_getup_stance_height as finish
import plan_getup_support_waypoints as waypoint
from check_getup_waypoint_segments import retime
from plan_getup_settled_target import terminal_transition
from plan_getup_supported_neck_return import solve as plan_neck
from plan_getup_training_rearward import plan as plan_rearward
from screen_getup_terminal_height_reserve import SelfContact, inspect, keep_support
from screen_getup_terminal_tilt import limit_trunk_angle
from screen_getup_upright_stance import solve as solve_endpoint


def plan(model, cfg, pose, floor_load_bw, mode):
    """Use only current geometry, measured head/left/right loads and active skill."""
    q=np.asarray(pose,dtype=float)
    loads=np.asarray(floor_load_bw,dtype=float)
    assert q.shape==(model.nq,) and loads.shape==(3,) and np.isfinite(q).all() and np.isfinite(loads).all()
    crit=cfg["environment"]["criteria"]
    height=crit["nominal_height_m"]
    tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1.,1.)))
    if mode!=0 or not 25<=tilt<=40 or abs(q[2]-height)>crit["height_tolerance_m"] or min(loads)<.01:
        return None,{"status":"outside-entry","tilt_deg":float(tilt),"floor_load_bw":loads.tolist()}
    data=mujoco.MjData(model)
    names=cfg["walking"]["joint_names"]
    addr=np.array([model.jnt_qposadr[model.joint("robot/"+n).id] for n in names])
    stand=np.array(cfg["policy_home"]["stand-and-base"])
    normal=np.array(cfg["left_hip"]["pivot"]["sole_normal_local"])
    # Keep both feet fixed if possible. Otherwise move the currently lighter loaded foot.
    for mobile in (None,int(np.argmin(loads[1:]))):
        fit,end=solve_endpoint(model,data,q,addr,normal,stand,height,adapt_height=True,
                               adapt_pitch=True,adapt_roll=True,mobile_foot=mobile)
        if fit["eligible"]:break
    else:
        return None,{"status":"no-supported-endpoint"}
    guard=SelfContact(model,data,q)
    lower=height-crit["height_tolerance_m"]
    with keep_support(waypoint,model,data,guard):
        _,path=waypoint.solve_path(model,data,q,end,clearance=True)
    endpoint=inspect(model,data,path[-1])
    with keep_support(finish,model,data,guard):
        if endpoint["height_mm"]<1000*lower or (endpoint["margin_mm"] or 0)<5:
            path=np.vstack([path,finish.extend(model,data,path[-1],lower)])
        path=np.vstack([path,finish.extend(model,data,path[-1],path[-1,2]-.003)])
        base,_=retime(np.vstack([path,finish.extend(model,data,path[-1],path[-1,2]-.003)]))
        with limit_trunk_angle(model,data,8.):
            upright=finish.extend(model,data,path[-1],path[-1,2]-.003)[-1]
    if len(base)>160:
        return None,{"status":"base-path-exceeds-clock","base_controls":len(base)}
    prefix=terminal_transition(base,upright)
    index=names.index("neck_pitch")
    active=np.r_[np.arange(6),[addr[i]-1 for i,n in enumerate(names) if n.startswith(("left_","right_"))]]
    neck=plan_neck(model,data,prefix[-1],addr[index],stand[index],active)
    start=inspect(model,data,neck[0])
    floor=min(start["left_floor_mm"],start["right_floor_mm"])
    for pose in neck:
        shape=inspect(model,data,pose)
        pose[2]+=max(0.,floor-min(shape["left_floor_mm"],shape["right_floor_mm"]))/1000
    tail,rows=plan_rearward(model,data,neck,addr,names,head_floor=0.)
    np.testing.assert_allclose(tail[0],prefix[-1],rtol=0,atol=1e-7)
    joined=np.vstack((prefix,np.repeat(prefix[-1:],200-len(prefix),axis=0),tail))
    step=float(np.max(abs(np.diff(joined[:,addr],axis=0))))
    checks=dict(status="planned",anchor="both-fixed" if mobile is None else ("left-mobile","right-mobile")[mobile],
                base_controls=len(base),total_controls=len(joined),max_joint_step_rad=step,
                static_and_supported_tail=sum(int(r["static_ok"])*int(r["support_ok"]) for r in rows),tail_controls=len(rows),
                minimum_head_floor_mm=min(r["head_floor_mm"] for r in rows))
    if step>.040001 or checks["static_and_supported_tail"]!=len(rows):
        return None,dict(checks,status="path-check-incomplete")
    return joined,checks
