"""Recompute the protected roll phenotype separately for each observed branch."""
import csv,json
import numpy as np
from compare_world216_entry import ROOT,verified
from roll_landing_latch import RollLandingLatch


def main():
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    out=ROOT/"records/reports/recorded-entry-native-return";rows=[];summary=[]
    keys=("active","quaternion","head_quaternion","height","angular_velocity","ground_contact","head_contact","foot_contact","head_penetration_m","joint_envelope_ok","qpos")
    fork_entry=None
    for stage in ("live_first_support_full_route","recorded_entry_native_return"):
        n=nodes[stage];f=verified(ROOT/n["collection"],n["collection_sha256"]);raw=json.loads(f.read_bytes())
        cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
        for role,b in raw["branches"].items():
            latch=RollLandingLatch(cfg["roll_route"]["roll"]["criteria"],1)
            r=[]
            for part in b.get("chunks",[]):
                if part["last"]<600 or part["first"]>709:continue
                with np.load(verified(f.parent/role/part["file"],part["sha256"])) as z:
                    ids=np.flatnonzero((z["control"]>=600)&(z["control"]<=709))
                    arr={k:z[k][ids,216:217] for k in keys}
                    ts=z["control"][ids]
                for j,t in enumerate(ts):
                    assert t==600+len(r)
                    s={k:a[j] for k,a in arr.items()}
                    # Frame 600 was logged before the second arm rewound; its true start is the first fork.
                    if stage=="recorded_entry_native_return" and t==600:
                        if role=="selected-first":fork_entry=s
                        else:s=fork_entry
                    latch.advance(s)
                    r.append(dict(source=stage,arm=role,control=int(t),angle_deg=float(np.degrees(latch.angle[0])),
                        supported_deg=float(np.degrees(latch.supported[0])),head=int(s["head_contact"][0]),
                        left=int(s["foot_contact"][0,0]),right=int(s["foot_contact"][0,1]),
                        trunk_speed=float(np.linalg.norm(s["angular_velocity"][0])),height_m=float(s["qpos"][0,2])))
            if not r:continue
            rows+=r
            landmark=next((v for v in r if v["control"]==615),None)
            peak=max(v["angle_deg"] for v in r);support=max(v["supported_deg"] for v in r)
            summary.append(dict(source=stage,arm=role,last_control=r[-1]["control"],peak_deg=peak,peak_supported_deg=support,
                last_angle_deg=r[-1]["angle_deg"],head_only_at_615=bool(landmark and (landmark["head"],landmark["left"],landmark["right"])==(1,0,0)),
                rollback_at_709=bool(peak>350 and support<330 and r[-1]["control"]==709 and r[-1]["angle_deg"]<290)))
    for name,data in (("world216-native-traces",rows),("world216-native-summary",summary)):
        with (out/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    for r in summary:print(r)


if __name__=="__main__":main()
