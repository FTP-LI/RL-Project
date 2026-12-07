"""Summarize actual intervention and terminal holding for fixed cases; align response to handoff."""
import csv
import json
from pathlib import Path
import numpy as np
from check_final_standing_components import main as verify_terminal

ROOT=Path(__file__).resolve().parents[2]
STAGE="getup-supported-pitch-damping"
OUT=ROOT/"records/reports"/STAGE


def read(name,stage):
    with (ROOT/"records/reports"/stage/name).open() as f:return list(csv.DictReader(f))


def main(stage=STAGE):
    verify_terminal(stage)
    a=read("pitch-and-hip.csv",stage);scores=read("world-results.csv",stage);terminal=read("terminal-components.csv",stage)
    dose=read("corrected-targets.csv",stage);rows=[]
    for w in (176,223,677):
        for role in ("first-support-a","first-support-b",stage.removeprefix("getup-")):
            s=[r for r in a if int(r["world"])==w and r["role"]==role]
            limited=[r for r in s if int(r["ms"])<=1000]
            t=next(r for r in terminal if r["role"]==role and int(r["world"])==w)
            result=next(r for r in scores if r["role"]==role and int(r["world"])==w)
            event=[r for r in dose if int(r["world"])==w and float(r["target_change_rad"])>3e-5] if role==stage.removeprefix("getup-") else []
            rows.append(dict(role=role,world=w,handoff_control=s[0]["control"],changed_controls=len(event),
                first_changed_step=event[0]["control"] if event else "",peak_change_rad=max([float(r["target_change_rad"]) for r in event],default=0.),
                first_1s_pitch_rms_rad_s=float(np.sqrt(np.mean([float(r["horizontal_pitch_rad_s"])**2 for r in limited]))),
                longest_stable_ms=t["longest_stable_ms"],terminal_stable_steps=t["stable_samples"],complete=result["complete"]))
    with (ROOT/"records/reports"/stage/"fixed-response.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(rows)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--stage",default=STAGE)
    main(parser.parse_args().stage)
