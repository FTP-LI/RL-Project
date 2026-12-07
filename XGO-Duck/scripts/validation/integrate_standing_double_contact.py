"""Integrate the two-foot force couple from archived per-contact-centre measurements."""
import csv
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "records/reports/getup-standing-yaw-wrench"


def main():
    with (OUT / "momentum-balance.csv").open() as f:
        dt = {(r["role"],r["world"]): float(r["dt_ms"]) for r in csv.DictReader(f)}
    feet = defaultdict(dict)
    with (OUT / "loaded-contact-centres.csv").open() as f:
        for r in csv.DictReader(f):
            key = r["role"], r["world"], int(r["control"]), int(r["substep"])
            feet[key][r["foot"]] = [float(r[k]) for k in ("dx_m","dy_m","fx_n","fy_n","yaw_nm")]
    impulses = defaultdict(list)
    for (role,world,k,i), pair in feet.items():
        if len(pair)!=2:
            continue
        a,b = pair["left"],pair["right"]
        dx,dy,fx,fy = (x-y for x,y in zip(a[:4],b[:4]))
        couple = 0.5*(dx*fy-dy*fx)
        midpoint = 0.5*((a[0]+b[0])*(a[3]+b[3])-(a[1]+b[1])*(a[2]+b[2]))
        local = a[-1]+b[-1]-couple-midpoint
        impulses[role,world,k].append((couple,midpoint,local))
    with (OUT / "double-contact-impulses.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("role","world","control","double_substeps","couple_mNms","midpoint_mNms","local_mNms"))
        for (role,world,k), values in sorted(impulses.items()):
            writer.writerow((role,world,k,len(values),*(dt[role,world]*sum(v) for v in zip(*values))))


if __name__=="__main__":
    main()
