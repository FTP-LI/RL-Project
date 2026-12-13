"""Check live motor receipts, full route scores, command speeds and actual recordings."""
from unittest.mock import patch
from pathlib import Path
import numpy as np
import run_online_standing_transfer as live
import review_online_second_dwell as focus
import archive_live_first_support_route as archive
import audit_online_route_entries as entries
import replay_online_command_speeds as speed
import plot_online_second_dwell as chart
import render_online_second_dwell as video
from review_online_second_dwell import table,rows,verified,read,ROOT
OUT=live.REPORT
STAGE=live.STAGE

def receipts(cfg,raw):
    directory=ROOT/cfg["record"];summary=[];packets=[]
    idx=cfg["walking"]["joint_names"].index("neck_pitch")
    for role,b in raw["branches"].items():
        p=directory/role
        events=read(verified(p/"pivot-journal/dwell-events.json",b["dwell_events_sha256"]))
        with np.load(verified(p/"pre-roll-standing.npz",b["standing_sha256"])) as z:
            target=z["actual_target"]
        with np.load(verified(p/"trace-0501-0600.npz",next(a["sha256"] for a in b["chunks"] if a["first"]==501))) as z:
            rolling=(z["mode"][-1]==1)&(z["roll_phase"][-1]==1)
        for label,ev in events.items():
            w=int(label)
            entry=next((r["control"] for r in ev if r["entry"]),None)
            neck=[r for r in ev if "held" in r]
            assert len(neck)<=8 and not any("delivered" in r for r in ev)
            for r in neck:
                k=r["control"]
                got=float(target[k-100,w,idx])
                assert entry is None or k<entry
                assert abs(got-r["held"])<2e-5 and abs(got-target[k-101,w,idx])<2e-5
                assert r["proposed"]>got+1e-5
                packets.append(dict(role=role,world=w,command=k,original_rad=r["proposed"],actual_rad=got,angle_rad=r["angle"]))
            summary.append(dict(role=role,world=w,standing_entry=entry,neck_packets=len(neck),held_ms=20*len(neck),
                first_held=neck[0]["control"] if neck else None,roll600=int(rolling[w]),command1125=int(w in b["command_entry_worlds"])))
    table(OUT/"neck-cases.csv",summary)
    if packets:table(OUT/"neck-delivery.csv",packets)
    print("Neck release observations",len(packets),"commands in",len(summary),"planned paths")

def audit():
    entries.main(live.KEY)
    node=read(ROOT/"project.json")["goal_execution"][live.KEY]
    raw=read(verified(ROOT/node["collection"],node["collection_sha256"]))
    assert not raw["hardware_io"] and not raw["learning_updates"] and not raw["reserved_seed_used"]
    if "result" not in node:
        print("Incomplete attempt",raw.get("reason"),flush=True)
        raise RuntimeError("Inspect observed-route.json before scoring")
    cfg=read(verified(live.PLAN,node["protocol_sha256"]))
    assert cfg["environment"]["seed"]==1257 and cfg["live_getup"]["controller"]=="neck-release"
    with patch.object(archive,"stage",live):archive.main()
    receipts(cfg,raw)
    with patch.multiple(focus,STAGE=STAGE,OUT=OUT):focus.main()
    def frozen(path):
        assert path.name=="online_second_dwell_route.json"
        return cfg
    if (OUT/"command-performance.csv").is_file():
        checked=[];score=rows(OUT/"command-performance.csv")
        with patch.multiple(speed,STAGE=STAGE,OUT=OUT,read=frozen):
            for role in sorted({r["role"] for r in score}):
                for obs in speed.compute(role):
                    rec,=[r for r in score if r["role"]==role and r["command"]==obs["command"]]
                    assert int(rec["entered"])==obs["entered"]
                    for f in ("mean_along_command","mean_slip_m_s"):
                        assert abs(float(rec[f])-obs[f])<1e-5
                    checked.append(obs)
        table(OUT/"independent-speeds.csv",checked)
    with patch.object(chart,"OUT",OUT):
        chart.plot();chart.tracking()
    with patch.multiple(video,STAGE=STAGE,OUT=OUT,read=frozen):video.main()

if __name__=="__main__":audit()
