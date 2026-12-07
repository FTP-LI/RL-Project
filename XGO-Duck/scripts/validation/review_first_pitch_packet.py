"""Measure angular response to one matched native motor packet at 4 ms intervals."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    out=Path("records/reports/getup-first-pitch-packet")
    rows=[]
    for path in sorted(out.glob("world-*.json")):
        raw=path.read_bytes()
        d=json.loads(raw)
        k=d["control"]
        assert d["snapshot"]["physical"]["counters"]==[k,5*k]
        a,b,c=d["trials"]
        assert [x["arm"] for x in (a,b,c)]==["original-a","original-b","candidate"]
        np.testing.assert_array_equal(a["target"],b["target"])
        peak=np.max(np.abs(np.subtract(c["target"],a["target"])))
        assert peak>3e-5
        sign=np.sign(d["forecast"])
        for j in range(5):
            states=[arm["samples"][j] for arm in (a,b,c)]
            rates=[np.array(state["qvel"][3:6]) for state in states]
            motor=np.max(np.abs(np.subtract(states[2]["motor"],states[0]["motor"])))
            rows.append(dict(world=d["world"],control=k,time_ms=(j+1)*4,target_change_rad=peak,
                           before_pitch_rad_s=d["before_qvel"][4],original_a_pitch=rates[0][1],
                           original_b_pitch=rates[1][1],candidate_pitch=rates[2][1],
                           projected_direction_delta_vs_a=sign*(rates[2][1]-rates[0][1]),
                           projected_direction_delta_vs_b=sign*(rates[2][1]-rates[1][1]),
                           original_a_total=np.linalg.norm(rates[0]),original_b_total=np.linalg.norm(rates[1]),
                           candidate_total=np.linalg.norm(rates[2]),candidate_motor_delta=motor,
                           repeat_motor_delta=np.max(np.abs(np.subtract(states[1]["motor"],states[0]["motor"]))),
                           source_sha256=hashlib.sha256(raw).hexdigest()))
    assert rows
    with (out/"packet-response.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print([(r["world"],r["control"],round(r["original_a_total"],5),round(r["original_b_total"],5),round(r["candidate_total"],5)) for r in rows if r["time_ms"]==20])


if __name__=="__main__":
    main()
