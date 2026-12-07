"""Compare onset of bilateral yaw couple and trunk yaw in matched handoff windows."""
import csv
from pathlib import Path
from collections import defaultdict

OUT = Path(__file__).resolve().parents[2] / "records/reports/getup-standing-yaw-wrench"


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def main():
    feet = defaultdict(dict)
    for row in read("loaded-contact-centres.csv"):
        key = row["role"], int(row["world"]), int(row["control"]), int(row["substep"])
        feet[key][row["foot"]] = [float(row[k]) for k in ("dx_m", "dy_m", "fx_n", "fy_n")]
    windows = defaultdict(dict)
    for row in read("impulses.csv"):
        role, world, control = row["role"], int(row["world"]), int(row["control"])
        torques = []
        for substep in range(5):
            pair = feet.get((role, world, control, substep), {})
            if len(pair) != 2:
                break
            dx, dy, fx, fy = (a-b for a,b in zip(pair["left"],pair["right"]))
            torques.append(0.5*(dx*fy-dy*fx))
        torque = sum(torques)/5 if len(torques)==5 else None
        windows[role,world][control] = (int(row["ms_from_handoff"]),torque,float(row["body_yaw_end_rad_s"]))
    # Match the first reversal using only past packets. Check if a real-time
    # observer could distinguish renewed acceleration from settling.
    phases = []
    for case in read("last-100ms.csv"):
        role, world = case["role"], int(case["world"])
        last = int(case["last_control"])
        first_sign = None
        reversal = None
        previous = None
        for k, (ms, torque, omega) in sorted(windows[role, world].items()):
            if ms < 0 or k > last:
                continue
            direction = 1 if omega > 0 else -1
            if abs(omega) >= 0.3:
                if first_sign is None:
                    first_sign = direction
                elif direction != first_sign and reversal is None:
                    reversal = k
            if reversal is not None and previous is not None:
                opposite = -first_sign
                phases.append(dict(role=role, reference=case["reference"], world=world,
                                   success=case["complete"], step=k, reversal=reversal,
                                   since_reversal_ms=20*(k-reversal), torque_nm=torque,
                                   yaw_rad_s=omega,
                                   growing_in_reversed_direction=int(opposite*omega>=0.3 and
                                       opposite*(omega-previous)>0),
                                   assisting_torque=int(torque is not None and opposite*torque>=0.04)))
            previous = omega
    with (OUT/"couple-after-reversal.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=phases[0])
        writer.writeheader()
        writer.writerows(phases)
    results = []
    for case in read("last-100ms.csv"):
        role, world = case["role"], int(case["world"])
        last = int(case["last_control"])
        stream = windows[role,world]
        for limit in (0.02, 0.04, 0.08):
            for speed in (0.3, 1.0):
                onset = rate = first_sign = rate_sign = None
                for k,(ms,tau,omega) in sorted(stream.items()):
                    if ms<0 or k>last:
                        continue
                    if onset is None and tau is not None and abs(tau)>=limit:
                        onset,first_sign=k, (1 if tau>0 else -1)
                    if rate is None and abs(omega)>=speed:
                        rate,rate_sign=k, (1 if omega>0 else -1)
                results.append(dict(role=role,reference=case["reference"],world=world,success=case["complete"],
                                    last_control=last,torque_nm=limit,speed_rad_s=speed,torque_step=onset,
                                    torque_sign=first_sign,rate_step=rate,rate_sign=rate_sign,
                                    lead_ms=None if onset is None or rate is None else (rate-onset)*20))
    with (OUT/"couple-onset.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    for r in results:
        if r["reference"] in ("176","223") and r["torque_nm"]==0.04 and r["speed_rad_s"]==0.3 and r["role"].startswith("first"):
            print(r["role"],r["reference"],r["world"],r["success"],r["torque_step"],r["torque_sign"],r["rate_step"],r["rate_sign"],r["lead_ms"])


if __name__=="__main__":
    main()
