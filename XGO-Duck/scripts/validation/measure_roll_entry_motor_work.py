"""Integrate measured joint work over consecutive solver samples before head support."""
import csv
import json
import numpy as np
from screen_getup_terminal_height_reserve import ROOT, checked, geometry, write_rows


def main():
    n=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["roll_entry_response"]
    f=checked(ROOT/n["collection"],n["collection_sha256"]);run=json.loads(f.read_bytes())
    cfg=json.loads(checked(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    archive=checked(f.parent/"entry-response.npz",run["entry_response_sha256"])
    p=ROOT/"records/reports/getup-guidance-full-route/roll-loss-pairs.csv"
    with p.open() as stream:pairs=list(csv.DictReader(stream))
    target=ROOT/"records/reports/roll-supported-momentum";rows=[]
    with np.load(archive) as z:
        worlds=z["worlds"].tolist();names=z["joint_names"].tolist();roles=z["role"]
        tau=z["torque"].astype(float);q=z["qpos"].astype(float);times=z["time"];loads=z["load_bw"];channels=z["load_channels"].tolist()
    address=np.asarray(run["qpos_joint_addresses"])
    gear=[]
    for j,name in enumerate(names):
        jid=model.joint("robot/"+name).id;assert model.jnt_qposadr[jid]==address[j]
        matches=np.flatnonzero(model.actuator_trnid[:,0]==jid)
        assert len(matches)==1 and not model.actuator_gear[matches[0],1:].any()
        gear.append(model.actuator_gear[matches[0],0])
    for pair in pairs:
        role=pair["role"];idx=[worlds.index(int(pair[k])) for k in ("miss","matched")]
        m=roles==role
        t=times[m][:,idx];qt=q[m][:,idx][:,:,address];torque=tau[m][:,idx]*gear
        assert t.shape==(400,2) and np.allclose(np.diff(t,axis=0),.001,atol=2e-6)
        # Consecutive measured poses bound each interval, including the time spent under contact.
        work=.5*(torque[1:]+torque[:-1])*np.diff(qt,axis=0)
        for begin,end in ((1,20),(20,100),(100,220),(220,280)):
            segment=work[begin-1:end-1]
            normal=loads[m][begin-1:end][:,idx,channels.index("head")]
            for j,name in enumerate(names):
                net=segment[:,:,j].sum(0)
                positive=segment[:,:,j].clip(min=0).sum(0)
                rows.append(dict(role=role,miss=pair["miss"],matched=pair["matched"],first_ms=begin,last_ms=end,joint=name,
                    miss_net_j=net[0],matched_net_j=net[1],net_difference_j=net[1]-net[0],
                    miss_positive_j=positive[0],matched_positive_j=positive[1],head_load_max_bw=float(normal.max())))
    write_rows(target/"paired-motor-work.csv",rows)
    for role in sorted(set(roles)):
        selected=sorted((r for r in rows if r["role"]==role and r["miss"]=="103" and r["first_ms"]==100),
                        key=lambda r:-abs(r["net_difference_j"]))
        print(role,[(r["joint"],round(r["net_difference_j"],4)) for r in selected[:4]],selected[0]["head_load_max_bw"])


if __name__=="__main__":
    main()
