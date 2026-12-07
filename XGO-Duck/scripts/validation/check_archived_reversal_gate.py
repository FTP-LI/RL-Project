"""Offline parity check using archived world-frame rates and separate foot impulses."""
import csv
from collections import defaultdict
from pathlib import Path
from standing_reversal_gate import ReversalGate

root=Path(__file__).resolve().parents[2]
out=root/"records/reports/getup-standing-yaw-wrench"

def main():
    with (out/"body-momentum-packets.csv").open() as f:
        data=defaultdict(list)
        for r in csv.DictReader(f):
            data[r["role"],r["world"]].append(r)
    with (out/"reversal-braking-events.csv").open() as f:
        expected=list(csv.DictReader(f))
    for e in expected:
        gate=ReversalGate()
        first=None
        for r in data[e["role"],e["world"]]:
            k=int(r["control"])
            if int(r["ms_from_handoff"])<0 or k>=int(e["stop_exclusive"]):
                continue
            hit=gate.update(float(r["yaw_world_after"]),float(r["left_mNms"])*.001,float(r["right_mNms"])*.001)
            if hit:
                first=k+1
                break
        assert str(first or "")==e["earliest_command"],(e,first)
    print("Archived first eligible command or no trigger matched for",len(expected),"role-world pairs.")

if __name__=="__main__":
    main()
