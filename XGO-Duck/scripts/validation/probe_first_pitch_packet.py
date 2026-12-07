"""Branch the first live correction for each focus world before its native 20 ms action executes."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import evaluate_pitch_hold_development as prior

route=prior.route
KEY="getup_first_pitch_packet"
STAGE=KEY.replace("_","-")
REPORT=route.ROOT/"records/reports"/STAGE
PLAN=route.ROOT/"configs/experiments"/(KEY+".json")


def collect(env,cfg,actors,folder,observer,watch,ledger):
    original_adjust=prior.PitchRateHold.adjust
    step=env.step
    physical=env.sim.step
    recorder=route.release.recorder
    controller=None
    pending={}
    results={}
    origins=env.scene.env_origins[:,:2].cpu().numpy()
    home=np.asarray(cfg["environment"]["model_home"])
    focus=(176,404)
    class LiveController(recorder.Composition):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            nonlocal controller
            controller=self

    def detect(policy,k,q,v,last,command,points,standing):
        before=command.copy()
        e=original_adjust(policy,k,q,v,last,command,points,standing)
        if e is not None:
            w=int(np.argmin(np.linalg.norm(origins-q[:2],axis=1)))
            if w in focus and w not in results:
                np.testing.assert_array_equal(q,env.sim.data.qpos[w].cpu().numpy())
                pending[w]=(k,before,command.copy(),e)
        return e

    def branch(raw):
        if not pending:
            return step(raw)
        info=prior.source.previous.physical.gpu_sample()
        cap=int((info["total_mib"]*cfg["composition"]["observer"]["gpu_memory_fraction_limit"]-info["used_mib"])*1024**2)
        fork=prior.source.base.StandingFork(env,controller,actors["getup"],cap)
        proof=fork.restore()
        # Controller output and policy memory have already been computed. Each trial applies exactly one native packet.
        term=env.action_manager.get_term("joint_pos")
        for w,(k,before,after,event) in pending.items():
            assert env.common_step_counter==k
            original=raw[w].clone()
            delivered=original.cpu().numpy()+home
            assert min(np.abs(delivered-before).max(),np.abs(delivered-after).max())<3e-5
            trials=[]
            for label,goal in (("original-a",before),("original-b",before),("candidate",after)):
                assert fork.restore()==proof
                raw[w].copy_(torch.as_tensor(goal-home,dtype=raw.dtype,device=raw.device))
                samples=[]
                def measure():
                    physical()
                    samples.append(dict(qpos=env.sim.data.qpos[w].cpu().tolist(),qvel=env.sim.data.qvel[w].cpu().tolist(),
                                        motor=env.sim.data.ctrl[w].cpu().tolist()))
                with patch.object(env.sim,"step",measure):
                    step(raw)
                np.testing.assert_allclose(term._processed_actions[w].cpu().numpy(),goal,rtol=0,atol=3e-5)
                assert len(samples)==5
                trials.append(dict(arm=label,target=goal.tolist(),samples=samples))
            raw[w].copy_(original)
            assert fork.restore()==proof
            results[w]=dict(control=k,world=w,role=controller.pivot.folder.parent.name,snapshot=proof,
                           before_qvel=env.sim.data.qvel[w].cpu().tolist(),forecast=float(event[1]),trials=trials)
            route.write(REPORT/f"world-{w}.json",results[w])
            print("MATCHED_PITCH_PACKET",w,k,flush=True)
        pending.clear()
        return step(raw)

    with patch.object(recorder,"Composition",LiveController),patch.object(prior.PitchRateHold,"adjust",detect),patch.object(env,"step",branch):
        prior.collect(env,cfg,actors,folder,observer,watch,ledger)
    route.write(REPORT/"probe-index.json",dict(focus=list(focus),measured=sorted(results),substep_seconds=env.step_dt/5))
    ledger["matched_packet_worlds"]=sorted(results)


def main():
    if not PLAN.exists():
        p=route.read(route.PROJECT)
        previous=p["goal_execution"][prior.KEY]
        cfg=route.read(prior.PLAN,previous["protocol_sha256"])
        cfg.update(stage=STAGE,record="records/evaluations/"+STAGE)
        cfg["environment"]["run_id"]=STAGE
        cfg["packet_probe"]=dict(worlds=[176,404],control_seconds=.02,physics_steps=5,
                                 arms=["original-a","original-b","candidate"],training_updates=0)
        source=Path(__file__).resolve()
        cfg["references"][route.rel(source)]=route.sha(source)
        REPORT.mkdir(parents=True,exist_ok=True)
        route.write(PLAN,cfg)
        p["goal_execution"][KEY]=dict(status="sample-ready",protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        p["staged_training_request"].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,p)
    with patch.multiple(prior.source.base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=prior.ROLES,LABELS=prior.LABELS,collect=collect):
        prior.source.base.main()


if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
