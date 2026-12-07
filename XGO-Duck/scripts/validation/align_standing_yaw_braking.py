"""Align yaw reversal, braking and renewed rotation on the measured ground-vertical axis."""
import csv
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "records/reports/getup-standing-yaw-wrench"


def read(name):
    with (OUT / name).open() as source:
        return list(csv.DictReader(source))


def write(name, rows):
    with (OUT / name).open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    outcomes = {(r["role"], int(r["world"])): r for r in read("terminal-components.csv")}
    by_world = defaultdict(list)
    for r in read("body-momentum-packets.csv"):
        by_world[r["role"], int(r["world"])].append(r)
    summary, samples = [], []
    for (role, world), rows in by_world.items():
        terminal = outcomes[role, world]
        cutoff = int(terminal["first_failed_step"] or (int(rows[-1]["control"])+1))
        initial = reversal = brake = renewed = assisted = None
        slower = faster = 0
        for r in rows:
            k = int(r["control"])
            if int(r["ms_from_handoff"]) < 0 or k >= cutoff:
                continue
            before, after = (float(r[key]) for key in ("yaw_world_before", "yaw_world_after"))
            if initial is None:
                if abs(after) >= 0.3:
                    initial = 1 if after > 0 else -1
                continue
            direction = -initial
            if reversal is None:
                if direction*after < 0.3:
                    continue
                reversal = k
            diff = direction*(after-before)
            slower = slower+1 if diff < 0 and direction*after > 0 else 0
            faster = faster+1 if diff > 0 and direction*after >= 0.3 else 0
            if brake is None and slower == 2:
                brake = k
            if brake is not None and renewed is None and faster == 2:
                renewed = k
            row = dict(role=role, world=world, terminal_pass=terminal["terminal"], control=k,
                       since_reversal_ms=(k-reversal)*20, reversal_direction=direction,
                       signed_rate=direction*after, signed_rate_change=diff)
            for key in ("left_mNms", "right_mNms", "head_mNms", "trunk_delta_mNms", "head_neck_delta_mNms",
                        "left_leg_delta_mNms", "right_leg_delta_mNms", "whole_delta_mNms"):
                row["signed_"+key] = direction*float(r[key])
            # The packet is visible only after its last solve. Earliest action is k+1.
            if (assisted is None and renewed is not None and faster >= 2
                    and min(row["signed_left_mNms"],row["signed_right_mNms"]) > 0):
                assisted = k
            samples.append(row)
        summary.append(dict(role=role, world=world, terminal_pass=terminal["terminal"], stop_exclusive=cutoff,
                            reversal=reversal, braking_confirmed=brake, renewed_confirmed=renewed, both_feet_assist_confirmed=assisted,
                            earliest_command=None if assisted is None else assisted+1))
    write("reversal-braking-events.csv", summary)
    write("reversal-braking-packets.csv", samples)
    for r in summary:
        print(*r.values())


if __name__ == "__main__":
    main()
