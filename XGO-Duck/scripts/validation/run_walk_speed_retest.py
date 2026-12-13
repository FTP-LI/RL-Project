"""Fork the first preregistered landing repetition of each passing snapshot. Never move the score cutoffs."""
import fcntl,sys
from unittest.mock import patch
from pathlib import Path
import torch
import run_walk_speed_tracking as engine
import score_walk_speed_tracking as scoring
from analyze_walk_speed_tracking import ROOT,ROLES,NAMES,read,dump,digest
stage="walk-speed-retest"
file=ROOT/"configs/experiments/walk_speed_retest.json"
out=ROOT/"records/reports"/stage
def passes(groups,keys):
    a,b,c=groups
    ok=all(v['passed'] for v in groups)
    for name,stats in c["commands"].items():
        ok=ok and stats["complete"]>=max(z["commands"][name]["complete"] for z in [a,b])
        if name in keys:
            for key in ["full_mae","steady_mae"]:
                ok=ok and stats[key]<min(z["commands"][name][key] for z in [a,b])
    return bool(ok)
def main():
    g=read(ROOT/"project.json")["goal_execution"]
    cfg=read(file)
    assert g["walk_speed_retest"]["protocol_sha256"]==digest(file)
    assert not cfg["hardware_io"] and not cfg["learning_updates"]
    assert cfg['code']==digest(Path(__file__))
    plan_source=g['walk_speed_route']
    plan,ledger=[engine.route.read(ROOT/plan_source[n],plan_source[n+"_sha256"]) for n in ("protocol","collection")]
    original,_=engine.sources()
    assert original["seven_command"]==plan["seven_command"]
    assert original["forward_input_route"]["internal_input_m_s"]==.115
    # Restore the accepted command mapping while keeping the newly tested landing state.
    plan=dict(plan,forward_input_route=original["forward_input_route"])
    plan.pop("speed_trial",None)
    for n,sha in cfg["dependencies"].items():assert digest(ROOT/n)==sha
    release=ROOT/"records/evaluations"/cfg['source']/cfg['repetition']
    for role in ROLES:
        d=ROOT/cfg['decisions'][role]['file']
        assert read(d)['passed'] and digest(d)==cfg['decisions'][role]['sha256']
        snap=release/role/"entry/command-entry.pt"
        assert digest(snap)==cfg["snapshots"][role]==read(d)['proof'][cfg['repetition']][snap.name]
        for name in ["boundary.npz","entry-file.json","postures.json"]:
            assert digest(snap.with_name(name))==read(d)['proof'][cfg['repetition']][name]
    decisions={}
    with engine.setup(plan) as (env,actors),patch.object(engine,"RAW",release),patch.object(scoring,"RAW",release):
        for phase in ('single','combined'):
            for role in ROLES:
                record=decisions.setdefault(role,{})
                arms=['original-a','original-b','forward-0135','lateral-028'] if phase=='single' else ['combined']
                for arm in arms:
                    folder=release/role/arm
                    if not (folder/'receipt.json').exists():
                        print("BEGIN",role,arm,flush=True)
                        engine.trial(env,actors,plan,ledger,cfg,role,arm)
                    if not (folder/'result.json').exists():scoring.audit(plan,ledger,role,arm)
                    result=read(folder/'result.json')
                    assert result["snapshot_sha256"]==cfg['snapshots'][role]
                    assert read(folder/'receipt.json')['settings']==cfg["arms"][arm]
                    assert result['arm']==arm and result['role']==role
                    if arm.startswith("original"):
                        passed=result['passed']
                    else:
                        ref=[read(release/role/n/'result.json') for n in ['original-a','original-b']]
                        keys=NAMES[:1] if arm.startswith("forward") else NAMES[1:] if arm.startswith("lateral") else NAMES
                        passed=passes(ref+[result],keys)
                    record[arm]=dict(passed=passed,complete=result["complete"],sha256=digest(folder/'result.json'))
                    print("SCORED",role,arm,record[arm],flush=True)
                    dump(out/'progress.json',decisions)
            if not all(a['passed'] for data in decisions.values() for a in data.values()):break
    passed=all('combined' in d and all(item['passed'] for item in d.values()) for d in decisions.values())
    dump(out/'decision.json',dict(passed=passed,results=decisions))
if __name__=='__main__':
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
