"""Verify both originals' first motor packet and the intervention on the qualifying control."""
import csv
import json
from pathlib import Path
import numpy as np

folder=Path(__file__).resolve().parents[2]/"records/reports/getup-training-first-supported"
scores=[]
for seed in (1262,1263):
    info=json.loads((folder/f"seed-{seed}.json").read_bytes())["comparison"]
    start=info["fork_control"];arms=info["arms"]
    packet={}
    for arm in arms:
        with np.load(folder/f"seed-{seed}-{arm}.npz") as z:packet[arm]=z["targets"][0]
    np.testing.assert_allclose(packet["two-first"],packet["two-repeat"],atol=1e-6,rtol=0)
    assert arms["first-supported"]["entry"]==start
    assert all(arms[a]["entry"] is None or arms[a]["entry"]>start for a in ("two-first","two-repeat"))
    delta=packet["first-supported"]-packet["two-first"]
    scores.append(dict(seed=seed,first_candidate=start,first_original=arms["two-first"]["entry"],
        repeat_original=arms["two-repeat"]["entry"],maximum_first_sent_difference_rad=float(abs(delta).max()),
        changed_joints=int((abs(delta)>3e-5).sum())))
with (folder/"first-motor-packet.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=scores[0].keys());writer.writeheader();writer.writerows(scores)
print(scores)
