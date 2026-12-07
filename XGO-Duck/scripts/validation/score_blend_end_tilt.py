"""Require an actual actuator change before crediting any recovered fixed scene."""
import csv
import numpy as np
import test_getup_blend_end_tilt as stage
from review_getup_terminal_tilt import main as score


def main():
    score("score",stage)
    route=stage.route
    node=route.read(route.PROJECT)["goal_execution"][stage.KEY]
    src=route.ROOT/node["collection"]
    col=route.read(src,node["collection_sha256"])
    events=route.read(src.parent/"entry-forecast.json",col["entry_forecast_sha256"])
    role=stage.ROLES[-1]
    file=src.parent/role/"pre-roll-standing.npz"
    assert route.sha(file)==col["branches"][role]["standing_sha256"]
    with np.load(file) as z:
        delivered=z["actual_target"]
    changes=[]
    for e in events:
        if not e["withheld"]:
            continue
        assert e["role"]==role and e["exceeds"]
        w,k=e["world"],e["control"]
        actual=delivered[k-100,w]
        np.testing.assert_allclose(actual,e["no_handoff_target"],rtol=0,atol=3e-5)
        difference=float(np.max(np.abs(actual-e["usual_target"])))
        changes.append(dict(world=w,control=k,predicted_tilt_deg=e["predicted_tilt_deg"],target_change_rad=difference))
    d=route.read(stage.REPORT/"decision.json")
    active={v["world"] for v in changes if v["target_change_rad"]>3e-5}
    gains=sorted(active.intersection(d["new_over_accepted_and_both"]))
    result=dict(delayed_packets=len(changes),changed_worlds=sorted(active),verified_common_fixed_gains=gains,
                coverage=d["both_pose_coverage"],maintained=d["maintained_both_repeats"],
                eligible=len(gains)>=2 and d["both_pose_coverage"] and d["maintained_both_repeats"],
                learning_updates=0,independent_seed_used=False,collection_sha256=node["collection_sha256"])
    with (stage.REPORT/"withheld-targets.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["world","control","predicted_tilt_deg","target_change_rad"])
        writer.writeheader()
        writer.writerows(changes)
    route.write(stage.REPORT/"target-verdict.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
