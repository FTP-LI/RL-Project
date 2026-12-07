"""Summarize the fixed short-roll contact window for all state-swap arms."""
import csv
from collections import defaultdict
import numpy as np
from compare_world216_entry import REPORT


def main():
    groups=defaultdict(list)
    with (REPORT/"world216-entry-state.csv").open() as f:
        for r in csv.DictReader(f):groups[r["arm"]].append(r)
    rows=[]
    for arm,group in groups.items():
        x=np.array([[float(r[k]) for k in ("ms","left_bw","right_bw","head_bw","height_m")] for r in group])
        np.testing.assert_array_equal(x[:,0],np.arange(1,321))
        if arm=="original":ref=x.copy()
        if arm=="repeat":np.testing.assert_array_equal(x,ref)
        m=x[:,0]>=240
        head=x[m & (x[:,3]>.01),0];foot=x[m & (x[:,2]>.01),0]
        rows.append(dict(arm=arm,first_head_ms=int(head[0]) if head.size else "",last_right_ms=int(foot[-1]) if foot.size else "",
            right_loaded_samples_240_320=int(foot.size),right_load_at_300_bw=x[299,2],head_load_at_300_bw=x[299,3],
            right_impulse_bw_s=x[m,2].sum()*.001))
    with (REPORT/"world216-entry-state-summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for r in rows:print(r["arm"],r["first_head_ms"],r["last_right_ms"],round(r["right_load_at_300_bw"],4),round(r["right_impulse_bw_s"],5))


if __name__=="__main__":main()
