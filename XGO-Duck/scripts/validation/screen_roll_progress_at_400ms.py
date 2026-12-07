"""Test one early progress threshold across four complete-route development releases."""
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT, checked, write_rows
from roll_metrics import progress


def raw_roles(collection):
    names=list(collection["branches"])
    return ["selected-first","selected-repeat"]+[r for r in names if r not in ("selected-first","selected-repeat")]


def main():
    out=ROOT/"records/reports/roll-supported-momentum"
    goals=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    threshold=None
    summary=[];individual=[];effects=[]
    for stage in ("getup_guidance_full_route","neck_contact_full_route","roll_midpoint_neck_contact","roll_neck_pulse_timing"):
        node=goals[stage]
        f=checked(ROOT/node["collection"],node["collection_sha256"])
        c=json.loads(f.read_bytes())
        cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
        commands={w:k for k,ws in cfg["seven_command"]["groups"].items() for w in ws}
        assert len(commands)==896
        start=cfg["composition"]["roll_start_control"]
        short=stage.startswith("roll_")
        arms={}
        for role in raw_roles(c):
            br=c["branches"][role]
            pieces=[]
            parts=[(role,part) for part in br["chunks"]]
            if short:
                assert all(v==c["roll_fork"]["selected-first"] for v in c["roll_fork"].values())
                parts=[("selected-first",part) for part in c["branches"]["selected-first"]["chunks"] if part["last"]<=start]+[(role,part) for part in br["chunks"] if part["first"]>start]
            for owner,part in parts:
                lo,hi=max(start,part["first"]),min(start+20,part["last"])
                if lo>hi:continue
                with np.load(checked(f.parent/owner/part["file"],part["sha256"])) as z:
                    sl=slice(lo-part["first"],hi-part["first"]+1)
                    pieces.append({k:z[k][sl] for k in ("control","quaternion","ground_contact","roll_phase")})
            tr={k:np.concatenate([v[k] for v in pieces]) for k in pieces[0]}
            np.testing.assert_array_equal(tr["control"],np.arange(start,start+21))
            entered=tr["roll_phase"][0]==1
            assert np.all(tr["roll_phase"][:,entered]==1)
            theta=np.rad2deg(progress(tr)[1][-1])
            if threshold is None:
                # Use entry motion only. Admission labels play no part in selecting this threshold.
                threshold=float(np.quantile(theta[entered],.10))
            low=theta<threshold
            admitted=np.isin(np.arange(896),br["command_entry_worlds"])
            assert not np.any(admitted & ~entered)
            arms[role]=(entered,low,admitted)
            for w in np.flatnonzero(entered):
                individual.append(dict(stage=stage,role=role,world=w,command=commands[w],
                    supported_deg=theta[w],below_threshold=int(low[w]),command_admitted=int(admitted[w])))
            for group in ("all","strafe-left"):
                valid=entered if group=="all" else entered & np.array([commands[w]=="strafe-left" for w in range(896)])
                summary.append(dict(stage=stage,role=role,command=group,threshold_deg=threshold,
                    flagged=int((valid&low).sum()),flagged_later_missed=int((valid&low&~admitted).sum()),
                    unflagged=int((valid&~low).sum()),unflagged_later_missed=int((valid&~low&~admitted).sum())))
        if short:
            names=raw_roles(c);a,b,m=[arms[r] for r in names]
            np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(b[0],m[0])
            for label,group in [("all_slow",a[1]&b[1]&m[1]),("all_above",~(a[1]|b[1]|m[1])),
                                ("disagree",(a[1]|b[1]|m[1])&~(a[1]&b[1]&m[1]))]:
                take=group&a[0]
                effects.append(dict(stage=stage,agreement=label,entrants=int(take.sum()),
                    gained_vs_both=int((take&m[2]&~a[2]&~b[2]).sum()),
                    lost_vs_both=int((take&~m[2]&a[2]&b[2]).sum()),
                    original_outcome_disagreement=int((take&(a[2]!=b[2])).sum())))
    write_rows(out/"early-progress-treatment.csv",effects)
    write_rows(out/"early-progress-screen.csv",summary)
    write_rows(out/"early-progress-worlds.csv",individual)
    print(summary)


if __name__=="__main__":
    main()
