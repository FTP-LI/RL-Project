"""Read back the held-out release, actual commands and model selection from disk."""
from pathlib import Path
import json,hashlib,shutil
from unittest.mock import patch
import numpy as np
import imageio_ffmpeg
import replay_online_command_speeds as speeds
from review_online_second_dwell import ROOT,verified,read,rows,table

KEY="standing_transfer_independent"
OUT=ROOT/"records/reports"/KEY.replace("_","-")
ROLE="independent"
def main():
    project=read(ROOT/"project.json")["goal_execution"]
    node=project[KEY];dev=project["online_standing_transfer"]
    cfg=read(verified(ROOT/node["protocol"],node["protocol_sha256"]))
    old=read(verified(ROOT/dev["protocol"],dev["protocol_sha256"]))
    assert dev["both_repeats_passed"] and cfg["development_proof"]==dev["decision_sha256"]
    assert cfg["environment"]["seed"]==cfg["composition"]["seed"]==2247
    assert cfg["seven_command"]["groups"]!=old["seven_command"]["groups"]
    assert cfg["environment"]["split"]!=old["environment"]["split"]
    for key in ("models","policy_home","walking","upright_transfer","live_getup","neck_test","roll_route"):
        assert cfg[key]==old[key],key
    for key in ("criteria","model_home","joint_limits"):
        assert cfg["environment"][key]==old["environment"][key]
    for key in ("getup_weight_comparison","cross_comparison"):
        field="model_by_role" if key=="getup_weight_comparison" else "roll_by_role"
        assert set(cfg[key][field].values())==set(old[key][field].values())
    for name,m in cfg["models"].items():verified(ROOT/m["model"],m["model_sha256"])
    path=verified(ROOT/node["collection"],node["collection_sha256"]);raw=read(path)
    assert raw["reserved_seed_used"] and not raw["learning_updates"] and not raw["hardware_io"]
    assert raw["actual_slide_friction"]==.8 and raw["actor_weights_unchanged"]
    assert raw["protocol_sha256"]==node["protocol_sha256"]
    b=raw["branches"][ROLE];src=path.parent/ROLE
    result=read(verified(ROOT/node["result"],node["result_sha256"]))
    z=result["result"]
    assert result["source_decision"]==dev["decision_sha256"]
    assert result["collection_sha256"]==node["collection_sha256"]
    video=verified(src/b["video"]["file"],b["video"]["sha256"])
    shutil.copyfile(video,OUT/"route.mp4")
    stream=imageio_ffmpeg.read_frames(str(OUT/"route.mp4"));info=next(stream)
    count=sum(1 for _ in stream)
    assert count==z["video"]["frames"] and z["controls"]==b["controls"]
    assert all(v["actual_articulation_target_exact"] for v in z["verified_boundaries"].values())
    poses=[]
    for basis in ("requested","actual"):
        for name,row in z["getup"][basis].items():
            poses.append(dict(basis=basis,pose=name,total=row["episodes"],timely=row["timely_holds"],passed=row["passed"]))
    table(OUT/"postures.csv",poses)
    neck=[];cases=[]
    sub=src/"pivot-journal"
    ev=read(verified(sub/"dwell-events.json",b["dwell_events_sha256"]))
    selected=read(verified(sub/"measured-selection.json",b["measured-selection.json"]))
    with np.load(verified(src/"pre-roll-standing.npz",b["standing_sha256"])) as f:t=f["actual_target"]
    with np.load(verified(sub/"measured-targets.npz",b["measured-targets.npz"])) as f:
        np.testing.assert_allclose(t[f["control"]-100,f["world"]],f["target"],rtol=0,atol=2e-5)
    with np.load(verified(src/"trace-0501-0600.npz",next(a["sha256"] for a in b["chunks"] if a["first"]==501))) as f:
        rolling=(f["mode"][-1]==1)&(f["roll_phase"][-1]==1)
    entered=set(b["command_entry_worlds"])
    for item in selected:
        w=int(item["world"]);events=ev.get(str(w),[])
        assert not any("delivered" in a for a in events)
        if item["status"]=="planned":verified(sub/f"measured-path-{w}.npz",item["path_sha256"])
        entry=next((e["control"] for e in events if e["entry"]),None)
        held=[a for a in events if "held" in a];assert len(held)<=8
        for a in held:
            k=a["control"]
            assert entry is None or k<entry
            got=t[k-100,w,5]
            assert abs(got-a["held"])<2e-5 and abs(t[k-101,w,5]-got)<2e-5 and a["proposed"]>got+1e-5
            neck.append(dict(world=w,command=k,original=a["proposed"],actual=got))
        cases.append(dict(world=w,planned=item["status"],entry=entry,neck_packets=len(held),held_ms=len(held)*20,roll=int(rolling[w]),command=int(w in entered)))
    if neck:table(OUT/"neck-delivery.csv",neck)
    table(OUT/"neck-cases.csv",cases)
    commands=[]
    for cmd,ids in cfg["seven_command"]["groups"].items():
        assigned=set(ids);admitted=len(assigned&entered)
        assert len(assigned)==128 and admitted==z["command_admission"][cmd]
        row=z["commands"][cmd] if z["commands"] else None
        rawscore=row["original_command_score"] if row else None
        commands.append(dict(command=cmd,assigned=len(assigned),roll_entry=int(rolling[ids].sum()),admitted=admitted,
            complete=row["complete"] if row else None,functional=rawscore["functional_development_pass"] if row else None,
            speed=rawscore["signed_speed"] if row else None,slip=rawscore["contact_slip"] if row else None))
    table(OUT/"commands.csv",commands)
    if z["commands"]:
        with patch.multiple(speeds,OUT=OUT,read=lambda path:cfg):cross=speeds.compute(ROLE)
        for rec in cross:
            row,=[r for r in commands if r["command"]==rec["command"]]
            assert rec["entered"]==row["admitted"]
            assert abs(rec["mean_along_command"]-row["speed"])<1e-5
            assert abs(rec["mean_slip_m_s"]-row["slip"])<1e-5
        table(OUT/"speed-check.csv",cross)
    audit=dict(sha256=b["video"]["sha256"],frames=count,fps=info["fps"],controls=z["controls"],seed=2247,
        seconds=.02*z["controls"],held_commands=len(neck),qualifying_postures=all(r["passed"] for r in poses),
        landed=z["roll_complete"],complete=z["complete"],passed=result["passed"],unchanged_models=True,
        unchanged_controller=True,hardware_io=False,learning_updates=0)
    (OUT/"check.json").write_text(json.dumps(audit,indent=2))
    print(audit)

if __name__=="__main__":main()
