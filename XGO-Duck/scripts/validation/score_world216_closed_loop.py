"""Check repeatability and contact-pattern fidelity before interpreting the intervention."""
import csv
import json
import numpy as np
from compare_world216_entry import REPORT, STAGES


def read(name):
    with (REPORT/name).open() as f:return list(csv.DictReader(f))


def main():
    data=read("world216-closed-loop.csv")
    archive={int(r["control"]):r for r in read("world216-trace.csv") if r["stage"]==STAGES[-1]}
    signals=("head_bw","left_bw","right_bw","yaw_rad","height_m")
    def extract(label):
        rows=[r for r in data if r["arm"]==label]
        assert [int(r["ms"]) for r in rows]==list(range(1,321))
        return np.array([[float(r[k]) for k in signals] for r in rows])
    a,b,c=map(extract,("original","repeat","reference-yaw"))
    report={"repeat_peak_absolute_difference":dict(zip(signals,np.max(abs(a-b),axis=0).tolist())),
            "candidate_peak_absolute_difference":dict(zip(signals,np.max(abs(a-c),axis=0).tolist()))}
    # Stored reference flags refer to the arrived state, one control after the sent target.
    rows=[]
    for step in range(601,617):
        i=(step-600)*20-1;r=archive[step]
        rows.append(dict(control=step,recorded_foot_head="".join(r[k] for k in ("left_contact","right_contact","head_contact")),
             reconstructed_left_bw=a[i,1],reconstructed_right_bw=a[i,2],reconstructed_head_bw=a[i,0],
             candidate_left_bw=c[i,1],candidate_right_bw=c[i,2],candidate_head_bw=c[i,0],
             repeat_right_bw=b[i,2],height_error_mm=1000*a[i,4]-float(r["trunk_height_mm"])))
    with (REPORT/"world216-closed-loop-check.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    report["max_original_height_error_mm"]=max(abs(r["height_error_mm"]) for r in rows)
    (REPORT/"world216-closed-loop-check.json").write_text(json.dumps(report,indent=2))
    print(report)
    print(rows[11],rows[14])


if __name__=="__main__":main()
