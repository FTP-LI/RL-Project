"""Use the established joint response and terminal stability measures on this replay."""
from unittest.mock import patch

import check_supported_yaw_response as previous

# The helper's role names are part of the earlier archived protocol. Compute the
# same statistics with this candidate's name, preserving each recorded label.
import csv
import numpy as np
from check_final_standing_components import main as verify_terminal


def main():
    name="getup-reversal-yaw-damping"
    out=previous.ROOT/"records/reports"/name
    verify_terminal(name)
    with patch.object(previous,"OUT",out):
        trace=previous.read("yaw-and-hip.csv")
        scores=previous.read("world-results.csv")
        holds=previous.read("terminal-components.csv")
        targets=previous.read("corrected-targets.csv")
    rows=[]
    for hold in holds:
        role,w=hold["role"],hold["world"]
        if w not in ("176","223","677"):
            continue
        samples=[r for r in trace if r["world"]==w and r["role"]==role]
        first=[float(r["body_yaw_rad_s"]) for r in samples if int(r["ms"])<=1000]
        changes=[r for r in targets if r["world"]==w and float(r["target_change_rad"])>3e-5] if role=="reversal-yaw-damping" else []
        ok=next(r["complete"] for r in scores if r["world"]==w and r["role"]==role)
        rows.append(dict(role=role,world=w,handoff_control=samples[0]["control"],changed_controls=len(changes),
                         first_changed_step=changes[0]["control"] if changes else "",
                         peak_change_rad=max((float(r["target_change_rad"]) for r in changes),default=0.),
                         first_1s_yaw_rms_rad_s=np.sqrt(np.mean(np.square(first))),
                         longest_stable_ms=hold["longest_stable_ms"],terminal_stable_steps=hold["stable_samples"],complete=ok))
    with (out/"fixed-response.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    main()
