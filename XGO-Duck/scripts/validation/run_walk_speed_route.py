"""Run only the independently screened input factors under the original end-to-end checks."""
from pathlib import Path
from unittest.mock import patch
import fcntl
import numpy as np
import torch
import run_online_standing_transfer as previous
import nominal_skill_composition_controller as controller
from analyze_walk_speed_tracking import CFG,OUT,digest,read,ROOT,ROLES

dev=previous.dev
KEY="walk_speed_route"
STAGE=KEY.replace("_","-")
PLAN=ROOT/"configs/experiments"/(KEY+".json")
REPORT=ROOT/"records/reports"/STAGE
DECISION=OUT/"decision.json"
def freeze():
    project=read(dev.PROJECT);g=project["goal_execution"];s=project["staged_training_request"]
    assert not s["simulation_running"] and not s["learning_running"] and not s["deployment_authorized_now"]
    assert KEY not in g and not PLAN.exists()
    original=g[previous.KEY]
    cfg=dev.read(previous.PLAN,original["protocol_sha256"])
    result=read(DECISION)
    assert result["protocol_sha256"]==digest(CFG) and result["source_sha256"]==original["collection_sha256"]
    assert result["lateral_extension_sha256"]==digest(CFG.with_name("walk_speed_lateral.json"))
    passed=[k for k,v in result["decision"].items() if v["paired_pass"]]
    assert passed and set(passed)<={"lateral-028","forward-0135"}
    assert result["forward_extension_sha256"]==digest(CFG.with_name("walk_speed_forward.json"))
    assert cfg["environment"]["seed"]==1257 and cfg["live_getup"]["controller"]=="neck-release"
    assert cfg["forward_input_route"]["internal_input_m_s"]==.115
    if "forward-0135" in passed:cfg["forward_input_route"]["internal_input_m_s"]=.135
    cfg["speed_trial"]=dict(passed=passed,lateral_magnitude=.28 if "lateral-028" in passed else .24,
                            paired_sha256=digest(DECISION),holdout_used=False)
    cfg.update(stage=STAGE,record="records/evaluations/"+STAGE,independent_seed_reserved=None)
    cfg["environment"]["run_id"]=STAGE
    for p in (Path(__file__).resolve(),ROOT/"records/experiments"/STAGE/"protocol.md",DECISION):
        cfg["references"][dev.rel(p)]=dev.sha(p)
    REPORT.mkdir(exist_ok=True,parents=True);dev.write(PLAN,cfg)
    g[KEY]=dict(status="sample-ready",run_id=STAGE,protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN),development_seed=1257,changes=passed)
    s.update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True,current_protocol_execution="sample-ready")
    g.update(current_phase=STAGE,current_protocol=dev.rel(PLAN),current_protocol_execution="sample-ready")
    project.update(current_phase=STAGE)
    dev.write(dev.PROJECT,project)
    print("FROZEN",dev.sha(PLAN),passed,flush=True)

def collect(env,plan,actors,folder,observer,watch,ledger):
    # This is a simulation-only override. The original shared mapper stays byte-identical.
    magnitude=plan["speed_trial"]["lateral_magnitude"]
    assert magnitude in (.24,.28)
    class SpeedInput(controller.SevenCommandTurnFeedbackController):
        def advance(self,k,sensed):
            x,b=super().advance(k,sensed)
            if k>=1125:
                for name,sign in (("strafe-left",1),("strafe-right",-1)):
                    ids=plan["seven_command"]["groups"][name]
                    active=self.mode[ids]==controller.COMMAND
                    x[ids,49]=torch.where(active,sign*magnitude,x[ids,49])
            return x,b
    with patch.object(controller,"SevenCommandTurnFeedbackController",SpeedInput):
        previous.collect(env,plan,actors,folder,observer,watch,ledger)
    for role,branch in ledger["branches"].items():
        if branch["controls"]<=1125:continue
        with np.load(folder/role/"first-target-1125.npz") as z:
            for name,sign in (("strafe-left",1),("strafe-right",-1)):
                ids=np.array(plan["seven_command"]["groups"][name])
                ids=ids[z["mode"][ids]==controller.COMMAND]
                np.testing.assert_allclose(z["actor_input"][ids,49],sign*magnitude,atol=1e-6,rtol=0)
            branch["lateral_input_magnitude"]=magnitude

def score():
    dev.cross.score()
    project=dev.read(dev.PROJECT);node=project['goal_execution'][KEY]
    scored=dev.read(ROOT/node['result'],node['result_sha256'])
    assert not scored["reserved_seed_used"] and not scored["hardware_io"] and not scored["learning_updates"]
    base=read(OUT.parent/"online-standing-transfer/analysis.json")["results"]
    runs=scored["results"];assert tuple(runs)==ROLES
    both=all(x["passed_development_gate"] and x["controls"]==2125 for x in runs.values())
    comparison={}
    for label,population in (("original",base),("trial",runs)):
        completed=all(x["controls"]==2125 for x in population.values())
        comparison[label]=dict(roll=sum(x["roll_complete"] for x in population.values()),poses={
            basis:{name:[sum(x["getup"][basis][name][m] for x in population.values()) for m in ("timely_holds","episodes")]
            for name in ("prone","supine","left-side","right-side")} for basis in ("requested","actual")},
            groups={name:sum(x["commands"][name]["complete"] for x in population.values())
                    for name in base[ROLES[0]]["commands"]} if completed else None)
    a,b=comparison["original"],comparison["trial"]
    kept=bool(both and b["roll"]>=a["roll"] and all(b["groups"][n]>=v for n,v in a["groups"].items()))
    out=REPORT/"repeat-decision.json";assert not out.exists()
    dev.write(out,dict(both_passed=both,retained=kept,comparison=comparison,source=node['result_sha256'],
        development_seed=1257,roles={k:{m:v[m] for m in ("controls","roll_complete","complete","command_admission","passed_development_gate","video")} for k,v in runs.items()},
        learning_updates=0,hardware_io=False,holdout_used=False))
    node.update(both_repeats_passed=both,maintained=kept,decision=dev.rel(out),decision_sha256=dev.sha(out))
    dev.write(dev.PROJECT,project)
    print("DEVELOPMENT",both,"RETAINED",kept,flush=True)

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not PLAN.exists():freeze()
        with patch.multiple(previous.origin.online.previous.live.neck,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,collect=collect),patch.object(dev.reference,"score",score):
            previous.origin.online.previous.live.neck.main()
