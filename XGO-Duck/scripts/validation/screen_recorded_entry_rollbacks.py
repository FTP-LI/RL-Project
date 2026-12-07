"""Screen all eligible rolled worlds for the predeclared near-complete then rollback signature."""
import csv,json
import numpy as np
from compare_world216_entry import ROOT,verified
from roll_landing_latch import RollLandingLatch


def main():
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    out=ROOT/"records/reports/recorded-entry-native-return";rows=[];cases={}
    keys=("active","quaternion","head_quaternion","height","angular_velocity","ground_contact","head_contact","foot_contact","head_penetration_m","joint_envelope_ok")
    fork_entry=None
    for tag in ("live_first_support_full_route","recorded_entry_native_return"):
        n=nodes[tag];src=verified(ROOT/n["collection"],n["collection_sha256"])
        cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
        for role,b in json.loads(src.read_bytes())["branches"].items():
            latch=RollLandingLatch(cfg["roll_route"]["roll"]["criteria"],896)
            peak=np.zeros(896);supported=peak.copy();entered=None;last=599
            for p in b.get("chunks",[]):
                if p["last"]<600:continue
                with np.load(verified(src.parent/role/p["file"],p["sha256"])) as z:
                    ts=z["control"];ix=np.flatnonzero((ts>=600)&(ts<=709))
                    if not len(ix):continue
                    vs={k:z[k][ix] for k in keys}
                    if 600 in ts:
                        i=np.flatnonzero(ts==600).item()
                        entered=z["active"][i]&(z["mode"][i]==1)&(z["roll_phase"][i]==1)
                    for j,t in enumerate(ts[ix]):
                        assert t==last+1
                        state={k:a[j] for k,a in vs.items()}
                        if tag=="recorded_entry_native_return" and t==600:
                            if role=="selected-first":fork_entry=(state,entered.copy())
                            else:state,entered=fork_entry
                        latch.advance(state);last=t
                        peak=np.maximum(peak,np.degrees(latch.angle));supported=np.maximum(supported,np.degrees(latch.supported))
            if last!=709:continue
            q=np.degrees(latch.angle);ids=np.flatnonzero(entered&(peak>350)&(supported<330)&(q<290))
            cases[tag+"/"+role]=ids.tolist()
            for i in ids:rows.append(dict(stage=tag,arm=role,world=int(i),peak_deg=peak[i],supported_peak_deg=supported[i],angle_at_709_deg=q[i]))
    with (out/"batch-rollback.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=("stage","arm","world","peak_deg","supported_peak_deg","angle_at_709_deg"));w.writeheader();w.writerows(rows)
    print(cases)
    (out/"batch-rollback.json").write_text(json.dumps(cases,indent=2))


if __name__=="__main__":main()
