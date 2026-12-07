"""Compare 20-ms endpoint scoring against fine time measurements of unsupported forward rotation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from roll_metrics import progress, rotation

ROOT=Path(__file__).resolve().parents[2]
STAGE="roll-midturn-solved-loads"


def pitch(q):
    r=rotation(q)
    lateral=np.maximum(np.linalg.norm(r[...,:2,1],axis=-1),1e-6)
    f=(r[...,0,0]*r[...,1,1]-r[...,1,0]*r[...,0,1])/lateral
    return np.arctan2(-r[...,2,0],f)


def main(arm):
    folder=ROOT/"records/evaluations"/STAGE/"selected-repeat"/arm
    res=json.loads((folder/"result.json").read_bytes())
    with np.load(folder/"solver-window.npz") as z:
        k=z["state"];q=z["quaternion"];g=z["ground_contact"].astype(bool)
        before,after,load=z["before"],z["after"],z["normal_bw"]
        assert load.shape==(20*(len(k)-1),896,4)
        np.testing.assert_array_equal(z["elapsed_ms"],np.arange(381,961))
        np.testing.assert_allclose(before[::20],q[:-1],rtol=0,atol=5e-5)
        np.testing.assert_allclose(after[19::20],q[1:],rtol=0,atol=5e-5)
    geom,_,_=progress(dict(quaternion=q,ground_contact=g))
    control=np.maximum(np.diff(geom,axis=0),0)
    fine=np.maximum((pitch(after)-pitch(before)+np.pi)%(2*np.pi)-np.pi,0)
    loaded=load[:,:,0]>.01
    batched=loaded.reshape(len(k)-1,20,896)
    # Using a positive force threshold gives a separate physical diagnostic.
    # Ground-contact endpoint flags remain the official criterion.
    endpoint_angle=np.degrees((control*~g[1:]).sum(axis=0))
    unloaded_angle=np.degrees((fine*~loaded).sum(axis=0))
    marginal=np.degrees((fine*(load[:,:,0]<=.001)).sum(axis=0))
    mixed=(batched.any(axis=1)&~batched.all(axis=1))
    earlier_support=(~g[1:]&batched.any(axis=1))
    end_contact=(g[1:]&~batched.all(axis=1))
    rows=[]
    for w in res["entered"]:
        rows.append(dict(world=w,admitted=int(w in res["admitted"]),endpoint_air_deg=endpoint_angle[w],
                         unsupported_below_1pct_deg=unloaded_angle[w],unsupported_below_0p1pct_deg=marginal[w],
                         mixed_controls=int(mixed[:,w].sum()),no_endpoint_contact_but_earlier_load=int(earlier_support[:,w].sum()),
                         endpoint_contact_but_partial_unload=int(end_contact[:,w].sum()),
                         unsupported_ms=int((~loaded[:,w]).sum())))
    out=ROOT/"records/reports"/STAGE
    out.mkdir(exist_ok=True,parents=True)
    with (out/(arm+"-solved.csv")).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(arm,"entered",len(rows),"admitted",sum(r["admitted"] for r in rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=("original-a","original-b"))
    main(parser.parse_args().arm)
