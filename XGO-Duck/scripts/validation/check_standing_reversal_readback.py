"""Reconstruct causal gate decisions separately from the collection state machine."""
import csv
from collections import defaultdict

import test_getup_reversal_yaw_damping as stage


def main():
    route = stage.route
    node = route.read(route.PROJECT)["goal_execution"][stage.KEY]
    file = route.ROOT / node["collection"]
    collection = route.read(file,node["collection_sha256"])
    obs = route.read(file.parent/"reversal-observer.json",collection["reversal_observer_sha256"])
    events = route.read(file.parent/"yaw-damping.json",collection["yaw_damping_sha256"])
    emitted = {(e["role"],e["world"],e["control"]) for e in events}
    by_world = defaultdict(list)
    for o in obs:
        by_world[o["role"],o["world"]].append(o)
    rows = []
    for (role,world), records in by_world.items():
        first_sign = reversed_at = slowed_at = None
        speed_history = []
        growing_history = []
        slowing_history = []
        hits = []
        for i,o in enumerate(records):
            k = o["control"]
            assert o["source_control"] == k-1
            assert i == 0 or k == records[i-1]["control"]+1
            v = o["yaw_world"]
            confirmed = False
            if first_sign is None and abs(v)>=.3:
                first_sign = 1 if v>0 else -1
            if first_sign is not None and -first_sign*v>=.3 and reversed_at is None:
                reversed_at = k
            if reversed_at is not None:
                change = -first_sign*(v-speed_history[-1])
                directed = -first_sign*v
                growing_history.append(change>0 and directed>=.3)
                slowing_history.append(change<0 and directed>0)
                if len(slowing_history)>=2 and all(slowing_history[-2:]) and slowed_at is None:
                    slowed_at = k
                confirmed = (slowed_at is not None and all(growing_history[-2:])
                             and all(-first_sign*o[key]>0 for key in ("left_nms","right_nms")))
            assert bool(confirmed)==bool(o["eligible"])
            if confirmed:
                hits.append(k)
            else:
                assert (role,world,k) not in emitted
            speed_history.append(v)
        rows.append(dict(role=role,world=world,first_eligible_control=hits[0] if hits else "",
                         eligible_packets=len(hits),outputs=sum((role,world,k) in emitted for k in hits)))
    with (stage.REPORT/"gate-readback.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print([row for row in rows if row["world"] in (176,223,677,404,428)])


if __name__=="__main__":
    main()
