"""Reproduce the published contact and supported-rotation comparison using only Python."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
FOLDER=ROOT/"records/reports/measured-rise-live-planning-route"

def read(name):
    with (FOLDER/name).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))

def main():
    contacts={(r["release"],int(r["ms"])):r for r in read("scene94-contact.csv")}
    for label in ("current","previous_a","previous_b"):
        before=contacts[label,40];now=contacts[label,60]
        print(label,"40->60 ms: left contacts",before["left"],"->",now["left"],
              "; supported gain",round(float(now["supported_deg"])-float(before["supported_deg"]),2),"deg")
    assert contacts["current",60]["ground"]=="0"
    for release in ("previous_a","previous_b"):assert contacts[release,60]["left"]=="2"
    cases=read("forward-missed-worlds.csv")
    rolled=[r for r in cases if r["entered_roll"]=="1"]
    assert len(cases)==9 and len(rolled)==5
    assert all(float(r["peak_geometric_deg"])>=360 and float(r["peak_supported_deg"])<330 for r in rolled)
    assert all(r["first_missed_gate"]=="no-roll-entry" for r in cases if r["entered_roll"]=="0")
    achieved=128-len(cases)
    print("Forward admission:",achieved,"/ 128; short of 122 by",122-achieved)
if __name__=="__main__":
    main()
