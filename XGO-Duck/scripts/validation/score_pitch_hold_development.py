"""Require delivered, independently read-back joint changes in each newly recovered fixed world."""
import argparse
import json
import numpy as np
import evaluate_pitch_hold_development as stage
from review_getup_terminal_tilt import main as review


def main(action):
    if action=="video":
        from render_pitch_hold_development import main as render
        render()
        return
    review(action,stage,tuple(stage.LABELS[r] for r in stage.ROLES))
    if action!="score":return
    route=stage.route;node=route.read(route.PROJECT)["goal_execution"][stage.KEY]
    src=route.ROOT/node["collection"];raw=route.read(src,node["collection_sha256"])
    assert raw["status"]=="collected"
    staged=route.read(src.parent/"pitch-warnings.json",raw["pitch_warnings_sha256"])
    expected={(r["world"],r["control"]):r for r in staged if r["role"]==stage.ROLES[-1]}
    receipts=route.read(src.parent/"supported-receipts.json",raw["support_receipts_sha256"])
    candidate=stage.ROLES[-1];record=src.parent/candidate/"pre-roll-standing.npz"
    assert route.sha(record)==raw["branches"][candidate]["standing_sha256"]
    with np.load(record) as z:actual=z["actual_target"]
    verified=set();counts={}
    for r in receipts:
        if "uncorrected_target_rad" not in r:continue
        assert r["role"]==candidate
        key=r["world"],r["control"];original=np.asarray(r["uncorrected_target_rad"])
        sent=actual[r["control"]-100,r["world"]]
        np.testing.assert_allclose(sent,r["target_rad"],rtol=0,atol=3e-5)
        peak=np.abs(sent-original).max()
        assert peak>3e-5 and abs(peak-expected[key]["peak_target_delta_rad"])<=3e-5
        verified.add(key);counts[str(key[0])]=counts.get(str(key[0]),0)+1
    assert verified==set(expected)
    score=route.read(stage.REPORT/"decision.json");seen={w for w,k in verified}
    fixed=sorted(set(score["new_over_accepted_and_both"])&seen)
    result=dict(delivered_packets=len(verified),changed_packets_per_world=counts,verified_common_fixed_gains=fixed,
        coverage=score["both_pose_coverage"],maintained=score["maintained_both_repeats"],
        eligible=len(fixed)>=2 and score["both_pose_coverage"] and score["maintained_both_repeats"],
        learning_updates=0,independent_seed_used=False,collection_sha256=node["collection_sha256"])
    route.write(stage.REPORT/"target-verdict.json",result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("score","tracking","video"));main(p.parse_args().action)
