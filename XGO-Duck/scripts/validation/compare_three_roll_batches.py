"""Pair the same 896 scene IDs across three batches from one native checkpoint."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("roll-entry-lateral-median", "roll-entry-lateral-response", "roll-entry-repeated-loss")
ARMS = ("original-a", "original-b", "lateral-median")


def main():
    groups = json.loads((ROOT/"configs/experiments/online_route_with_entry_receipts.json").read_bytes())["seven_command"]["groups"]
    dest = ROOT/"records/reports"/STAGES[-1]
    cases = {i: {"world": i, "command": group} for group, ids in groups.items() for i in ids}
    assert set(cases) == set(range(896))
    rows = []
    digests, entrants = set(), set()
    for number, stage in enumerate(STAGES, start=1):
        admitted = []
        for arm in ARMS:
            f = ROOT/"records/evaluations"/stage/"selected-repeat"/arm/"result.json"
            res = json.loads(f.read_bytes())
            assert res["guard"] is None and res["steps"] == 525
            digests.add(res["snapshot_sha256"])
            entrants.add(tuple(res["entered"]))
            admitted.append(set(res["admitted"]))
        for i, case in cases.items():
            case[f"batch_{number}"] = "".join(str(int(i in pool)) for pool in admitted)
        for name, ids in groups.items():
            scores = [len(pool.intersection(ids)) for pool in admitted]
            originals_disagree = len((admitted[0] ^ admitted[1]).intersection(ids))
            rows.append(dict(batch=number, command=name, original_a=scores[0],original_b=scores[1],
                             candidate=scores[2],original_disagreements=originals_disagree))
    assert len(digests) == len(entrants) == 1
    for case in cases.values():
        codes = [case[f"batch_{i}"] for i in (1,2,3)]
        case["strict_losses"] = codes.count("110")
        case["strict_gains"] = codes.count("001")
    for file, table in (("three-batch-worlds.csv", list(cases.values())), ("three-batch-commands.csv",rows)):
        with (dest/file).open("w", newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)
    print("553", cases[553])
    for key in ("strict_losses", "strict_gains"):
        print(key, [w for w,c in cases.items() if c[key]==3])


if __name__=="__main__":
    main()
