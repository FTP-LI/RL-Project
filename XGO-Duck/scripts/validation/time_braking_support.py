"""Order sustained contact loss, outward tipping, and the first persistent loss of speed benefit."""
import argparse,csv
import numpy as np
from pathlib import Path
OUT=Path(__file__).resolve().parents[2]/"records/reports/getup-outward-force"


def sustained(mask,n=5):
    found=np.flatnonzero(np.convolve(mask.astype(int),np.ones(n,dtype=int),mode="valid")==n)
    return int(found[0]) if len(found) else None


def main(partial):
    suff="-partial" if partial else ""
    with (OUT/("outward-impulse"+suff+".csv")).open() as f:data=list(csv.DictReader(f))
    with (OUT/("tipping-impulse"+suff+".csv")).open() as f:
        torque=[r for r in csv.DictReader(f) if r["axis"]=="outward"]
    rows=[]
    for world in sorted({r["world"] for r in data}):
        ordered=lambda src,role:[r for r in src if r["world"]==world and r["role"]==role]
        def series(records,key):return np.array([float(r[key]) for r in records])
        base=ordered(torque,"original-a")
        if not base:continue
        for role in ("original-a","original-b","outward-force"):
            group=ordered(data,role);mom=ordered(torque,role)
            t=series(group,"ms");assert np.array_equal(t,series(mom,"ms"))
            result=dict(world=world,role=role)
            for key in ("left_bw","right_bw","head_bw"):
                load=series(group,key)
                i=sustained(load>.01 if key=="head_bw" else load<.10)
                result[key+"_first20ms"]=int(t[i]) if i is not None else ""
            diff=series(group,"outward_speed_difference_m_s")
            for key,mask in (("first_1mms_slower",diff<-.001),("first_1mms_faster",diff>.001),
                             ("first_extra_1deg_lean",series(mom,"lean_deg")-series(base,"lean_deg")>1)):
                i=sustained(mask)
                result[key]=int(t[i]) if i is not None else ""
            rows.append(result)
    if rows:
        with (OUT/("support-events"+suff+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");main(p.parse_args().partial)
