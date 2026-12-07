"""Check whether a geometric intervention can precede the first failed official terminal-hold sample."""
import csv
import numpy as np
from check_getup_rebound import FIXED
from check_development_support_polygon import ROOT,OUT,read_window,read
from measure_first_support_balance import write


def main():
    node=read(ROOT/"project.json")["goal_execution"]["getup_first_supported_handoff"]
    src=ROOT/node["collection"];raw=read(src,node["collection_sha256"]);cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    crit=cfg["environment"]["criteria"];dt=crit["step_dt"];end=550;first=end-round(crit["hold_seconds"]/dt)+1
    with (OUT/"braking-clock-events.csv").open() as f:events=list(csv.DictReader(f))
    with (OUT/"world-results.csv").open() as f:verdict={(r["role"],int(r["world"])):r for r in csv.DictReader(f)}
    result=[];signals=[]
    ids=sorted(set(FIXED)|{145,218,419})
    for role in ("early-first","early-repeat","first-supported"):
        tr=read_window(src.parent,dict(prefix=raw["prefix"],role=role,branch=raw["branches"][role]),ids,first,end,
                       ("quaternion","height","angular_velocity","original_feet","active","joint_envelope_ok"))
        q=tr["quaternion"].astype(float)
        up=1-2*(q[:,:,1]**2+q[:,:,2]**2);angular=np.linalg.norm(tr["angular_velocity"],axis=-1)
        flags=dict(height=abs(tr["height"]-crit["nominal_height_m"])<=crit["height_tolerance_m"],
                   tilt=up>=np.cos(np.radians(crit["tilt_max_deg"])),angular_speed=angular<=crit["angular_speed_max_rad_s"],
                   both_feet=tr["original_feet"].all(axis=-1),joint_range=tr["joint_envelope_ok"],active=tr["active"])
        for j,w in enumerate(ids):
            good=np.logical_and.reduce([v[:,j] for v in flags.values()])
            scored=verdict[role,w]
            assert good.all()==bool(int(scored["terminal"]))
            misses=np.flatnonzero(~good)
            fail=int(first+misses[0]) if len(misses) else None
            event=[int(r["control"]) for r in events if r["role"]==role and r["world"]==str(w)]
            onset=min(event) if event else None
            result.append(dict(role=role,world=w,fixed=int(w in FIXED),terminal=scored["terminal"],timely=scored["timely"],
                first_invalid_state=fail,failed_requirements=" ".join(k for k,v in flags.items() if fail and not v[fail-first,j]),
                first_geometric_opportunity=onset,margin_ms=round(1000*dt*(fail-onset)) if fail and onset else None))
            if fail:
                i=fail-first
                signals.append(dict(role=role,world=w,state=fail,height_m=tr["height"][i,j],tilt_deg=np.rad2deg(np.arccos(np.clip(up[i,j],-1,1))),
                    angular_speed_rad_s=angular[i,j],left=int(tr["original_feet"][i,j,0]),right=int(tr["original_feet"][i,j,1])))
    write("braking-deadline.csv",result);write("first-terminal-miss.csv",signals)
    print([r for r in result if r["world"] in (176,677)])


if __name__=="__main__":main()
