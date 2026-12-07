"""Generate a support-aware base path from a training pose rather than a development scene ID."""
import argparse
import csv
import json
import mujoco
import numpy as np
import plan_getup_support_waypoints as waypoint
import finish_getup_stance_height as finish
from screen_getup_terminal_height_reserve import ROOT, checked, geometry, SelfContact, inspect, balance, keep_support,write_rows
from check_getup_waypoint_segments import retime
from screen_getup_terminal_tilt import limit_trunk_angle
from plan_getup_settled_target import terminal_transition


def main(seed):
    out=ROOT/"records/reports/getup-training-entry-screen"
    goals=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    n=goals["nominal_low_friction_roll_multi_entry_bank_s"+str(seed)]
    src=checked(ROOT/n["collection"],n["collection_sha256"]);c=json.loads(src.read_bytes())
    trial=goals["getup_dwell_timing"];cfg=json.loads(checked(ROOT/trial["protocol"],trial["protocol_sha256"]).read_bytes())
    with (out/f"seed-{seed}.csv").open() as f:eligible=[r for r in csv.DictReader(f) if int(r["eligible"])]
    # Prefer a fixed-foot endpoint. Tie-break by world, then the smaller required translation.
    pick=min(eligible,key=lambda r:(r["anchor"]!="both-fixed",int(r["world"]),float(r["foot_shift_mm"])))
    w=int(pick["world"]);part=next(p for p in c["chunks"] if p["first"]<=175<=p["last"])
    with np.load(checked(src.parent/part["file"],part["sha256"])) as z:start=z["qpos"][175-part["first"],w].astype(float)
    with np.load(out/f"seed-{seed}-endpoints.npz") as z:end=z[f"w{w}_{pick['anchor']}"]
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    guard=SelfContact(model,d,start);crit=cfg["environment"]["criteria"];lower=crit["nominal_height_m"]-crit["height_tolerance_m"]
    with keep_support(waypoint,model,d,guard):
        _,q=waypoint.solve_path(model,d,start,end,clearance=True)
    endpoint=inspect(model,d,q[-1])
    with keep_support(finish,model,d,guard):
        if endpoint["height_mm"]<1000*lower or (endpoint["margin_mm"] or 0)<5:
            q=np.vstack([q,finish.extend(model,d,q[-1],lower)])
        q=np.vstack([q,finish.extend(model,d,q[-1],q[-1,2]-.003)])
        base,_=retime(np.vstack([q,finish.extend(model,d,q[-1],q[-1,2]-.003)]))
        with limit_trunk_angle(model,d,8.):
            tilted=finish.extend(model,d,q[-1],q[-1,2]-.003)
    if len(base)<=160:
        actual=terminal_transition(base,tilted[-1]);reaches=True
    else:
        actual=base;reaches=False
    np.testing.assert_allclose(actual[0],start,rtol=0,atol=1e-7)
    rows=[]
    for i,pose in enumerate(actual):
        geom=inspect(model,d,pose)
        rows.append(dict(seed=seed,world=w,anchor=pick["anchor"],control=175+i,
                    extra_self_mm=1000*np.maximum(0.,guard.depths()-guard.initial).max(),**geom))
    fit=balance(model,d,actual[-1],.8)
    write_rows(out/f"seed-{seed}-example.csv",rows)
    np.savez_compressed(out/f"seed-{seed}-example.npz",planned_qpos=actual)
    data=dict(seed=seed,world=w,anchor=pick["anchor"],base_controls=len(base),final_control=174+len(actual),
              fits_terminal_transition=reaches,maximum_joint_step_rad=float(np.max(abs(np.diff(actual[:,c["qpos_joint_addresses"]],axis=0)))),
              extra_self_peak_mm=max(r["extra_self_mm"] for r in rows),endpoint_height_mm=rows[-1]["height_mm"],
              endpoint_tilt_deg=rows[-1]["tilt_deg"],endpoint_static_feasible=fit["feasible"],peak_motor_fraction=fit["peak_fraction"])
    (out/f"seed-{seed}-example.json").write_text(json.dumps(data,indent=2,default=float));print(data,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("seed",type=int,choices=(1262,1263));main(parser.parse_args().seed)
