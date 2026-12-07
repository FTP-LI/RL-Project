"""Compare two releases of each discordant world using only their shared measured midroll window."""
import csv,json
import numpy as np
from score_roll_midturn_forces import ROOT,STAGE,pitch,progress

def main():
    src=ROOT/"records/evaluations"/STAGE/"selected-repeat"
    out=ROOT/"records/reports"/STAGE
    by_arm={}
    for role in ("original-a","original-b"):
        folder=src/role
        r=json.loads((folder/"result.json").read_bytes())
        with np.load(folder/"solver-window.npz") as z:
            quat,contact=z["quaternion"],z["ground_contact"].astype(bool)
            before,after,load=z["before"],z["after"],z["normal_bw"][:,:,0]
            t=z["elapsed_ms"]
            surfaces=z["normal_bw"][:,:,1:]
            vertical_speed=z["root_vz_m_s"].reshape(-1,20,896)
        geom,_,_=progress(dict(quaternion=quat,ground_contact=contact))
        forward=np.rad2deg(np.maximum(np.diff(geom,axis=0),0.))
        angle=np.rad2deg(np.maximum((pitch(after)-pitch(before)+np.pi)%(2*np.pi)-np.pi,0.))
        increments={
            "geometric_forward_deg":forward,
            "endpoint_supported_deg":forward*contact[1:],
            "force_supported_deg":(angle*(load>.01)).reshape(len(forward),20,-1).sum(1),
            "force_unsupported_deg":(angle*(load<=.01)).reshape(len(forward),20,-1).sum(1)}
        by_arm[role]=(set(r["admitted"]),set(r["entered"]),{k:v.cumsum(0) for k,v in increments.items()},contact[1:],surfaces.reshape(len(forward),20,896,3),vertical_speed)
    a,b=by_arm.values()
    assert a[1]==b[1]
    worlds=sorted(a[0]^b[0]);assert len(worlds)==43
    rows=[];boundaries=[]
    for w in worlds:
        fail,passed=(b,a) if w in a[0] else (a,b)
        for i,ms in enumerate(t[19::20]):
            row=dict(world=w,passed_arm="original-a" if passed is a else "original-b",elapsed_ms=ms)
            row.update({k:passed[2][k][i,w]-fail[2][k][i,w] for k in increments})
            rows.append(row)
            if passed[3][i,w] and not fail[3][i,w]:
                a_load=passed[4][i,:,w];b_load=fail[4][i,:,w]
                missing=float(row["endpoint_supported_deg"]-(rows[-2]["endpoint_supported_deg"] if i else 0.))
                boundaries.append(dict(world=w,elapsed_ms=ms,endpoint_advantage_deg=missing,
                    passed_supported_ms=int((a_load.sum(1)>.01).sum()),miss_supported_ms=int((b_load.sum(1)>.01).sum()),
                    passed_early_head_bw=float(a_load[:10,0].mean()),miss_early_head_bw=float(b_load[:10,0].mean()),
                    passed_vz_mid_m_s=float(passed[5][i,9,w]),miss_vz_mid_m_s=float(fail[5][i,9,w]),
                    passed_dominant=("head","left_foot","right_foot")[np.argmax(a_load.sum(0))],
                    miss_dominant=("head","left_foot","right_foot")[np.argmax(b_load.sum(0))]))
    with (out/"discordant-midroll-progress.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    with (out/"discordant-midroll-boundaries.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=boundaries[0]);wr.writeheader();wr.writerows(boundaries)
    for ms in (480,640,800,960):
        rs=[r for r in rows if r["elapsed_ms"]==ms]
        print(ms, [(k,round(float(np.median([r[k] for r in rs])),3),sum(r[k]>0 for r in rs)) for k in increments])
if __name__=="__main__": main()
