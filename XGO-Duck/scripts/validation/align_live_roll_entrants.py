"""Align the same five roll entrants at release and decompose forward angular credit."""
import csv
from pathlib import Path
import numpy as np
from review_nominal_skill_composition_handoff import read
from review_roll_landing_net_progress import read_window
from roll_metrics import progress

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/measured-rise-live-planning-route"

def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    with (OUT/"forward-missed-worlds.csv").open() as f:
        cases=[int(r["world"]) for r in csv.DictReader(f) if int(r["entered_roll"])]
    node=read(ROOT/"project.json")["goal_execution"]["neck_contact_full_route"]
    before=ROOT/node["collection"]
    current=ROOT/"records/evaluations/measured-rise-live-planning-route/collection.json"
    rows=[];pairs=[];traces={}
    for key,src,role in (("current",current,"selected-first"),("previous_a",before,"selected-first"),("previous_b",before,"selected-repeat")):
        ledger=read(src);cfg=read(src.parent/"protocol.json",ledger["protocol_sha256"])
        k=cfg["composition"]["roll_start_control"]
        branch=ledger["branches"][role]
        tr=read_window(src.parent,dict(prefix=ledger["prefix"],role=role,branch=branch),cases,k,k+50,
            ("quaternion","ground_contact","head_contact","roll_phase","original_feet"))
        geom,credit,_=progress(tr);geom=np.degrees(geom);credit=np.degrees(credit)
        loss=np.diff(geom-credit,axis=0,prepend=(geom-credit)[:1])
        airborne=np.cumsum(np.where(tr["ground_contact"],0,loss),axis=0)
        tilted=np.cumsum(np.where(tr["ground_contact"],loss,0),axis=0)
        np.testing.assert_allclose(geom-credit,airborne+tilted,atol=1e-7)
        traces[key]=(geom,credit,airborne,tilted,tr["ground_contact"])
        for j,w in enumerate(cases):
            for t in range(len(geom)):
                rows.append(dict(release=key,world=w,ms=20*t,ground=int(tr["ground_contact"][t,j]),
                    head=int(tr["head_contact"][t,j]),feet=int(np.sum(tr["original_feet"][t,j])),geometric_deg=geom[t,j],
                    supported_deg=credit[t,j],uncredited_airborne_deg=airborne[t,j],uncredited_lateral_deg=tilted[t,j]))
    current=traces["current"]
    for key in ("previous_a","previous_b"):
        other=traces[key]
        for j,w in enumerate(cases):
            delta=other[1][:,j]-current[1][:,j]
            leads=np.flatnonzero(delta>=3)
            if not len(leads):continue
            i=leads[0]
            pairs.append(dict(world=w,comparison=key,first_supported_lead_3deg_ms=i*20,
                geometric_lead_deg=other[0][i,j]-current[0][i,j],
                extra_uncredited_airborne_deg=current[2][i,j]-other[2][i,j],
                extra_uncredited_lateral_deg=current[3][i,j]-other[3][i,j],supported_lead_deg=delta[i]))
            np.testing.assert_allclose(sum(list(pairs[-1].values())[-4:-1]),delta[i],atol=1e-7)
    save("roll-first-second.csv",rows)
    if pairs:save("roll-first-leads.csv",pairs)
    print("Aligned",len(rows),"states;",len(pairs),"first leads")
if __name__=="__main__":
    main()
