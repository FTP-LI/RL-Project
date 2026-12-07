"""Screen whether moving weight between the two measured foot pressure centers could cover the forward capture point."""
import argparse,csv
from collections import defaultdict
from math import sqrt
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/getup-loaded-contact-motion"


def main(partial=False):
    tail="-partial" if partial else ""
    with (OUT/("loaded-pressure"+tail+".csv")).open() as f:
        groups=defaultdict(lambda:defaultdict(list))
        for r in csv.DictReader(f):
            groups[r["seed"],r["world"],r["role"]][int(r["ms"])].append(r)
    rows=[];windows=[]
    for (seed,world,role),times in sorted(groups.items()):
        streak=0;first="";last_side=None;best=0;previous=None
        for ms,feet in sorted(times.items()):
            if len(feet)!=2 or min(float(r["load_bw"]) for r in feet)<.10:
                streak=0;continue
            speed=float(feet[0]["forward_speed_m_s"]);com=float(feet[0]["com_m"])
            point=com+speed*sqrt(float(feet[0]["com_z_m"])/9.81)
            back,front=sorted(feet,key=lambda r:float(r["cop_m"]))
            rear,fore=float(back["cop_m"]),float(front["cop_m"])
            share=float(front["load_bw"])/(float(back["load_bw"])+float(front["load_bw"]))
            cop=rear+(fore-rear)*share
            required=(point-rear)/(fore-rear) if fore-rear>1e-6 else None
            possible=speed>0 and point-cop>.002 and fore>=point
            same=previous is not None and ms==previous+4 and front["foot"]==last_side
            streak=(streak+1 if same else 1) if possible else 0
            if streak==5 and first=="":first=ms
            best=max(best,streak);previous=ms;last_side=front["foot"]
            rows.append(dict(seed=seed,world=world,role=role,ms=ms,front_foot=front["foot"],
                front_share=share,share_to_capture=required,missing_pressure_mm=1000*(point-cop),
                available_front_mm=1000*(fore-point),forward_m_s=speed,opportunity=int(possible)))
        windows.append(dict(seed=seed,world=world,role=role,first_20ms_confirmed=first,longest_ms=4*best))
    for fn,items in (("transfer-window",windows),("transfer-samples",rows)):
        if items:
            with (OUT/(fn+tail+".csv")).open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
    print(windows)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");main(p.parse_args().partial)
