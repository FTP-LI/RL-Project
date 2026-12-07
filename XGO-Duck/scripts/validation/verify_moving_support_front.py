"""Check timing, recorded ONNX packets and shared pre-intervention physics for each release."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
FOLDER=ROOT/"records/reports/getup-moving-edge-capture"
ROLES=("original-a","original-b","moving-front-preview")


def verify(case,zero_speed=False):
    roles=ROLES[:2]+(("zero-speed-walk" if zero_speed else ROLES[2]),)
    receipt=json.loads((case/"receipt.json").read_bytes())
    _,seed,_,world=case.name.split("-")
    fork=receipt["fork_control"]
    start=[];targets=[];outputs=[];poses=[];obs=[]
    for role in roles:
        packet=receipt["capture_request_by_role"][role]
        with np.load(case/(role+".npz")) as trace:
            counts=trace["measurements"][:,0]
            assert receipt["common_prefix_physics_samples"]==sum(counts<fork)
            poses.append(trace["qpos"][counts<fork])
            targets.append(trace["targets"])
            assert len(targets[-1])*5==len(counts)
            first=int(counts[0])
        with np.load(case/(role+"-inference.npz")) as net:
            obs.append(net["observations"]);outputs.append(net["outputs"])
            assert obs[-1].shape==(packet["requested_packets"],61)
            assert outputs[-1].shape==(len(obs[-1]),14)
            if len(obs[-1]):np.testing.assert_allclose(obs[-1][:,48],0. if zero_speed and role==roles[2] else .20,atol=1e-7)
        start.append(packet["start"])
    for j in (1,2):
        np.testing.assert_array_equal(poses[0],poses[j])
        np.testing.assert_array_equal(targets[0][:fork-first],targets[j][:fork-first])
    assert start[0]==start[1] and min((k for k in start if k is not None),default=550)==fork
    if zero_speed:
        assert start[2]==start[0]
        if start[0] is not None:
            np.testing.assert_array_equal(obs[0][0],obs[1][0])
            np.testing.assert_array_equal(np.delete(obs[0][0],48),np.delete(obs[2][0],48))
    versus=[]
    for original in targets[:2]:
        diff=np.max(abs(targets[2]-original),axis=1)
        changed=np.flatnonzero(diff>3e-5)
        versus.append(int(changed[0])+first if len(changed) else None)
    return dict(seed=seed,world=world,fork=fork,common_samples=len(poses[0]),original_a_request=start[0],
                original_b_request=start[1],candidate_request=start[2],first_motor_difference_vs_a=versus[0],
                first_motor_difference_vs_b=versus[1])


def main(zero_speed=False):
    folder=FOLDER.with_name("getup-walk-zero-request") if zero_speed else FOLDER
    rows=[verify(case,zero_speed) for case in sorted(folder.glob("seed-*-world-*")) if (case/"receipt.json").is_file()]
    assert len(rows)==6
    with (folder/"branch-timing.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(rows)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--zero-speed",action="store_true")
    main(parser.parse_args().zero_speed)
