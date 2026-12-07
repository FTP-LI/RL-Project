"""Count the terminal standing samples still needed by scenes that entered the roll."""
import csv
import json
from check_getup_neck_target_handoff import ROOT, write_rows


def main(stage="getup_transfer_tilt"):
    report=ROOT/"records/reports"/stage.replace("_","-")
    with (report/"world-results.csv").open() as f:
        worlds={(r["role"],r["world"]):r for r in csv.DictReader(f)}
    with (report/"stable-intervals.csv").open() as f:holds=list(csv.DictReader(f))
    rows=[]
    for h in holds:
        z=worlds[h["role"],h["world"]]
        # The longest interval can be used as an ending interval only if it actually reaches 550.
        if h["hold_last"]!="550" or z["roll_entry"]!="1":continue
        successful_samples=551-int(h["hold_first"])
        rows.append(dict(role=h["role"],world=h["world"],stable_from=int(h["hold_first"]),
                         stable_through=550,ending_stable_ms=successful_samples*20,
                         samples_missing=max(0,150-successful_samples),roll_entry=1))
    write_rows(report/"ending-hold-gap.csv",rows)
    print([r for r in rows if r["role"]=="fifteen-tilt"])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("stage",nargs="?",default="getup_transfer_tilt")
    main(parser.parse_args().stage)
