"""Recompute the standing handoff from measured policy observations and actual routed modes."""
import csv,json
import numpy as np
from compare_world216_entry import ROOT,verified


def main():
    stage="online_route_with_entry_receipts"
    n=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage]
    file=verified(ROOT/n["collection"],n["collection_sha256"])
    run=json.loads(file.read_bytes());cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
    ctl=cfg["sequence"]["controller"];cmd={w:k for k,ws in cfg["seven_command"]["groups"].items() for w in ws}
    assert ctl["standing_dwell_controls"]==25
    out=ROOT/"records/reports/online-route-with-entry-receipts";rows=[];entry_rows=[]
    for arm,b in run["branches"].items():
        if not b.get("standing_sha256"):continue
        branch=file.parent/arm
        with np.load(verified(branch/"pre-roll-standing.npz",b["standing_sha256"])) as z:
            x=z["actor_input"][426:451,:,:6];mode=z["mode"][450]
        assert x.shape==(25,896,6)
        g=x[:,:,3:6];norm=np.linalg.norm(g,axis=-1);speed=np.linalg.norm(x[:,:,:3],axis=-1)
        upright=(norm>0)&(-g[:,:,2]>=norm*np.cos(np.deg2rad(ctl["observed_tilt_max_deg"])))
        quiet=speed<=ctl["observed_angular_speed_max_rad_s"]
        bad=~(upright&quiet)
        np.testing.assert_array_equal(~bad.any(axis=0),mode==1)
        hand=branch/"pivot-journal/live-standing-handoffs.json"
        handoffs={r["world"]:r["control"] for r in json.loads(verified(hand,b["handoff_sha256"]).read_bytes())} if b.get("handoff_sha256") else {}
        with np.load(verified(branch/"pre-roll-standing.npz",b["standing_sha256"])) as z:
            gravity=z["actor_input"][:,:,3:6]
        for part in b["chunks"]:
            jobs=[(w,t,k) for w,t in handoffs.items() if w in (404,672,677) for k in range(t-1,t+3) if part["first"]<=k<=part["last"]]
            if not jobs:continue
            with np.load(verified(branch/part["file"],part["sha256"])) as z:
                q=z["qpos"]
                for w,t,k in jobs:
                    quat=q[k-part["first"],w,3:7].astype(float);quat/=np.linalg.norm(quat)
                    obs_g=gravity[k-100,w]
                    entry_rows.append(dict(arm=arm,world=w,relative_ms=(k-t)*20,control=k,
                        simulated_tilt_deg=np.degrees(np.arccos(np.clip(1-2*(quat[1]**2+quat[2]**2),-1,1))),
                        observed_tilt_deg=float(np.degrees(np.arccos(np.clip(-obs_g[2]/np.linalg.norm(obs_g),-1,1))))))
        for w in np.flatnonzero(bad.any(axis=0)):
            fail=np.flatnonzero(bad[:,w]);j=fail[-1]
            rows.append(dict(arm=arm,world=int(w),command=cmd[w],fixed8=int(w in (152,176,223,297,404,428,439,677)),
                observed_blend_start=handoffs.get(w,""),tilt_misses=int((~upright[:,w]).sum()),speed_misses=int((~quiet[:,w]).sum()),
                last_failed_control=int(526+j),final_ready_samples=int(24-j),max_tilt_deg=float(np.rad2deg(np.arccos(np.clip(-g[:,w,2]/norm[:,w],-1,1))).max()),
                max_angular_speed_rad_s=float(speed[:,w].max())))
    if entry_rows:
        with (out/"measured-tilt-at-entry.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=entry_rows[0]);writer.writeheader();writer.writerows(entry_rows)
    if rows:
        with (out/"getup-standing-dwell.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print("Standing misses",len(rows),[(r["arm"],r["world"],r["tilt_misses"],r["speed_misses"]) for r in rows if r["fixed8"]])


if __name__=="__main__":main()

