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
        if z["roll_entry"]!="1":continue
        if "ending_samples" in h:
            successful_samples=int(h["ending_samples"])
        elif h["hold_last"]=="550":
            successful_samples=551-int(h["hold_first"])
        else:
            continue
        rows.append(dict(role=h["role"],world=h["world"],stable_from=551-successful_samples if successful_samples else "",
                         stable_through=550,ending_stable_ms=successful_samples*20,
                         samples_missing=max(0,150-successful_samples),roll_entry=1))
    write_rows(report/"ending-hold-gap.csv",rows)
    print([r for r in rows if r["role"]=="fifteen-tilt"])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("stage",nargs="?",default="getup_transfer_tilt")
    main(parser.parse_args().stage)
