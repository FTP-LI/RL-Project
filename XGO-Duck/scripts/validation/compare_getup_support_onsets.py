"""Recheck the archived same-controller repetitions from the published 20 ms table."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "records/reports/roll-neck-pulse-timing"


def main():
    with (ROOT / "getup-223-428-series.csv").open() as f:
        source = list(csv.DictReader(f))
    with (ROOT / "getup-223-428-holds.csv").open() as f:
        holds = list(csv.DictReader(f))
    rows = []
    for world in ("223", "428"):
        index = {r["role"]: int(r["complete_getup"]) for r in holds
                 if r["world"] == world and r["stage"] == "getup_neck_limit_matched_trial"}
        assert sorted(index.values()) == [0, 1]
        winner, other = sorted(index, key=index.get, reverse=True)
        a, b = [[r for r in source if r["world"] == world and r["role"] == role
                 and r["stage"] == "getup_neck_limit_matched_trial"] for role in (winner, other)]
        assert [r["release_ms"] for r in a] == [r["release_ms"] for r in b]
        for key, threshold in [("head", 1), ("feet", 1), ("tilt_deg", 3), ("height_mm", 3), ("angular_speed", .3)]:
            differences = [float(x[key]) - float(y[key]) for x, y in zip(a, b)]
            onset = next((i for i in range(len(a)-2) if all(abs(v)>=threshold and v*differences[i]>0
                          for v in differences[i:i+3])), None)
            rows.append(dict(world=world, successful_role=winner, signal=key, threshold=threshold,
                             first_of_three_ms=a[onset]["release_ms"] if onset is not None else "",
                             success=a[onset][key] if onset is not None else "",
                             repeat=b[onset][key] if onset is not None else ""))
    with (ROOT / "getup-support-onsets.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["world"], row["signal"], row["first_of_three_ms"], row["success"], row["repeat"])


if __name__ == "__main__":
    main()
