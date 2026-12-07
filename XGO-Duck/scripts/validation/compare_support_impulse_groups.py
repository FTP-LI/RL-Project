"""Split support-aligned kinematics by seed, landing pose and foot planning mode."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/"records/reports/getup-first-supported-handoff"


def main():
    with (REPORT.parent/"getup-portable-entry-bank/coverage.csv").open() as f:
        cases={(r["seed"],r["world"]):r for r in csv.DictReader(f)}
    grouped=defaultdict(lambda:{True:[],False:[]})
    with (REPORT/"first-support-impulses.csv").open() as f:
        for row in csv.DictReader(f):
            case=cases[row["seed"],row["world"]]
            key=(row["seed"],case["actual_pose"],case["anchor"],int(row["ms"]))
            grouped[key][int(row["terminal_slow_ms"])>=500].append(row)
    results=[]
    for (seed,pose,anchor,ms),sides in sorted(grouped.items()):
        if not all(sides.values()):continue
        r=dict(seed=seed,pose=pose,anchor=anchor,ms=ms,held_cases=len(sides[True]),other_cases=len(sides[False]))
        for name in ("forward_speed_m_s","pitch_momentum_kg_m2_s","horizontal_impulse_Ns","pitch_impulse_Nms"):
            r["other_minus_held_median_"+name]=median(float(v[name]) for v in sides[False])-median(float(v[name]) for v in sides[True])
        results.append(r)
    with (REPORT/"first-support-matched-groups.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    print(len(results),"matched stratum/time rows")


if __name__=="__main__":main()
