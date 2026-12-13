"""Compare early integral memory from the stored pre-rise state."""
from pathlib import Path
import fcntl
from functools import partial
from unittest.mock import patch
import torch
import numpy as np
import capture_online_handoff_snapshot as src
from capture_online_handoff_snapshot import (
    current,base,route,gpu_sample,save_fork,load_fork,signature,digest,extra,put
)
from test_standing_transfer_repeatability import NeckRelease
from worker_rise_nominal_resume import frozen_packet as paired_plan

KEY='rise_memory_pair'
STAGE=KEY.replace('_','-')
ROOT=route.ROOT
PLAN=ROOT/'configs/experiments'/(KEY+'.json')
REPORT=ROOT/'records/reports'/STAGE
LOCAL=Path.home()/'XGO-Duck'/'rise-nominal-reserve'
ROLES=(*src.ROLES,'memory-90')
LABELS={**route.reference.LABELS,ROLES[-1]:'旧补偿保留九成'}
FORK=175
END=600

from check_getup_early_settled_dwell import Replay

class Meter(Replay):
    """Use the stock controller outside the early plateau. Only prior leg error decays, while the first update stays identical."""
    def step(self,w,k,short,path,q,v,sensed,prev,feet,head):
        clock=k+short
        if not 335<=clock<375:
            return super().step(w,k,short,path,q,v,sensed,prev,feet,head)
        old=self.integral.copy()
        normal=super().step(w,k,short,path,q,v,sensed,prev,feet,head)
        r=self.r
        legs=r["legs"]
        limit=r["limits"]
        goal=path[clock-175].copy()
        measured=q[r["addr"][legs]]
        enabled=bool(min(feet)>=.01 and q[2]>=.110 and 1-2*(q[4]**2+q[5]**2)>=np.cos(np.deg2rad(25)))
        def formula(retain):
            value=old.copy()
            if enabled:
                value[legs]=np.clip(retain*old[legs]+.1*(goal[legs]-measured),-.12,.12)
            sent=prev+np.clip(np.clip(goal+value,limit[:,0],limit[:,1])-prev,-.04,.04)
            return value,sent
        reference,out=formula(1.)
        assert np.array_equal(reference,self.integral) and np.array_equal(out,normal)
        # Retain 90% of past compensation only when enabled. Carry the actual accumulated state into the next phase.
        if self.retain!=1.:
            value,out=formula(self.retain)
            self.integral[:]=value
        self.early.append(dict(k=int(k),clock=int(clock),gain=.1,retain=self.retain,enabled=enabled,
            previous=prev.tolist(),goal=goal.tolist(),measured=measured.tolist(),
            old=old.tolist(),integral=self.integral.tolist(),normal=normal.tolist(),
            sent=out.tolist(),feet=np.asarray(feet).tolist(),height=float(q[2])))
        return out

class Trace(NeckRelease):
    retain=1.
    def __init__(self,*args):
        super().__init__(*args)
        self.replay=Meter(self.config)
        self.replay.retain=self.retain
        self.replay.early=[]

class EarlyRise(Trace):
    retain=.9


def collect(env,cfg,actors,folder,observer,watch,ledger):
    roles=iter(ROLES);proofs={}
    term=env.action_manager.get_term("joint_pos")
    state=LOCAL/"physical.pt.gz";memory=LOCAL/"paths.pt"
    receipt=folder/"handoff.json"
    class Pivot(current.Record):
        def __call__(self,env,k,action,previous,meter):
            # Before restoration the repeat has no independent path solver. Its prefix is excluded.
            if self.folder.parent.name!=ROLES[0] and k<FORK:return None
            if k==FORK:
                with patch.object(current.support,'MeasuredRise',EarlyRise if self.folder.parent.name==ROLES[-1] else Trace):
                    return super().__call__(env,k,action,previous,meter)
            return super().__call__(env,k,action,previous,meter)
        def save(self):
            super().save()
            route.write(self.folder/'early.json',{str(w):r.replay.early for w,r in self.rises.items()})
    class Entry(route.release.recorder.Composition):
        def action(self,k,sensed,previous):
            if k==100:self.role=next(roles)
            if k==FORK:
                gpu=gpu_sample()
                limit=cfg["composition"]["observer"]["gpu_memory_fraction_limit"]
                cap=int((gpu["total_mib"]*limit-gpu["used_mib"])*1024**2)
                fork=base.StandingFork(env,self,actors["getup"],cap)
                if self.role==ROLES[0]:
                    original=folder.parent/'rise-nominal-reserve/handoff.json'
                    assert route.sha(original)==cfg['references'][route.rel(original)]
                    receipt.write_bytes(original.read_bytes())
                obj=route.read(receipt)
                assert obj["paths_sha256"]==route.sha(memory)
                payload=torch.load(memory,weights_only=False,map_location=env.device)
                assert digest(signature(payload))==obj["memory"]
                put(self.pivot,payload)
                proof=load_fork(fork,state,obj["sha256"])
                assert proof==obj["proof"] and proof["physical"]["counters"]==[FORK,5*FORK]
                proofs[self.role]=dict(physical=proof,planner=obj["memory"])
                sensed.copy_(env.obs_buf["actor"]);previous.copy_(term.previous_target)
                print("RESTORED_HANDOFF",self.role,obj["worlds"],proof["physical"]["state_sha256"],flush=True)
            return super().action(k,sensed,previous)
    from concurrent.futures import ThreadPoolExecutor
    def workers(max_workers,mp_context):
        return ThreadPoolExecutor(max_workers=3)
    with patch.object(current.support,"ProcessPoolExecutor",workers),patch.object(current.support,"MeasuredRise",current.Rise),patch.object(route.release.recorder,"Composition",Entry),patch.object(route,"PlantedShift",partial(Pivot,observer=observer)),patch.object(route,"ROLES",ROLES):
        route.collect(env,cfg,actors,folder,observer,watch,ledger)
    assert len(proofs)==3 and all(t==proofs[ROLES[0]] for t in proofs.values())
    anchor=folder.parent/'rise-nominal-reserve/selected-first/pivot-journal/measured-entry.npz'
    with np.load(anchor) as ref:
        for role in ROLES:
            with np.load(folder/role/'pivot-journal/measured-entry.npz') as now:
                for key in ['worlds','qpos','mode','previous']:
                    np.testing.assert_array_equal(now[key],ref[key])
    ledger.update(early_restore=proofs,handoff_sha256=route.sha(receipt))
    for role,b in ledger["branches"].items():
        p=folder/role/"pivot-journal"
        for f in ("early.json","measured-entry.npz","measured-selection.json","dwell-events.json","live-standing-handoffs.json","measured-targets.npz"):
            b[f]=route.sha(p/f)
        with np.load(p/"measured-targets.npz") as z:
            controls,worlds,goal=z["control"],z["world"],z["target"]
        with np.load(p.parent/"pre-roll-standing.npz") as z:
            np.testing.assert_allclose(z["actual_target"][controls-100,worlds],goal,atol=2e-5,rtol=0)
    print("MATCHED_HANDOFF_RECEIPTS",flush=True)

def main():
    project=route.read(route.PROJECT)
    assert not project['staged_training_request']['simulation_running']
    assert not any(project['staged_training_request'][k] for k in ('learning_running','deployment_authorized_now'))
    assert project['goal_execution']['rise_integral_memory']['below_limit']==6
    assert project['goal_execution']['route_lag_full']['status']=='reviewed'
    assert LOCAL.exists() and not PLAN.exists()
    node=project['goal_execution']['accepted_route_nominal']
    cfg=route.read(ROOT/node['protocol'],node['protocol_sha256'])
    assert cfg['composition']['foot_friction']==1. and cfg['environment']['seed']==1257
    assert cfg['live_getup']['controller']=='neck-release'
    assert cfg['independent_seed_reserved']==2247
    cap=100+len(ROLES)*(END-100)
    cfg['environment']['run_id']=STAGE
    cfg['composition']['maximum_controls']=END
    cfg.update(stage=STAGE,record='records/evaluations/'+STAGE,maximum_unique_controls=cap,
        maximum_physics_substeps=cap*5,maximum_control_transitions=896*cap,
        entry_capture=dict(control=FORK,roles=ROLES,score_from=FORK+1,study='original twice and 90% early memory'))
    cfg['solver_comparison']['maximum_solver_launches']=500+len(ROLES)*route.matched.solve_count(END)
    for key,field in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
        slots=cfg[key][field]
        slots[ROLES[-1]]=slots[ROLES[0]]
    cfg['standing_pair']['roles']=list(ROLES)
    for f in [Path(__file__).resolve(),ROOT/node['protocol'],ROOT/'records/experiments'/STAGE/'protocol.md',
              ROOT/'records/experiments/rise-tail-balance/test.json',*[Path(__file__).with_name(name+'.py') for name in
              ['worker_rise_nominal_resume','capture_online_handoff_snapshot','getup_disk_fork','compare_rise_tail_balance',
               'plan_measured_getup_path','test_standing_transfer_repeatability','trace_rise_tail_balance']]]:
        cfg['references'][route.rel(f)]=route.sha(f)

    cfg['early_feedback']=dict(clock=[335,374],gain=.1,baseline_retention=1.,candidate_retention=.9,clamp=.12,slew=.04)
    for f in [ROOT/'configs/experiments/rise_feedback_start.json',ROOT/'records/reports/rise-feedback-start/check.csv',
              Path(__file__).with_name('check_getup_early_settled_dwell.py'),Path(__file__).with_name('getup_measured_route_control.py')]:
        cfg['references'][route.rel(f)]=route.sha(f)
    for f in (ROOT/'configs/experiments/rise_integral_memory.json',ROOT/'records/reports/rise-integral-memory/summary.csv',ROOT/'records/experiments/rise-memory-pair/run.sh'):
        cfg['references'][route.rel(f)]=route.sha(f)
    prior=ROOT/'records/evaluations/rise-nominal-reserve'
    for f in [prior/'handoff.json',prior/'selected-first/pivot-journal/measured-entry.npz',*sorted((prior/'sole-pairs').glob('*'))]:
        cfg['references'][route.rel(f)]=route.sha(f)
    route.write(PLAN,cfg)
    project['goal_execution'][KEY].update(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN))
    project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True,current_protocol_execution='sample-ready')
    project.update(current_phase=STAGE)
    project['goal_execution'].update(current_protocol=route.rel(PLAN),current_protocol_execution='sample-ready')
    route.write(route.PROJECT,project)
    with patch.object(current.support,'solve_packet',paired_plan),patch.object(current,'Rise',NeckRelease),patch.multiple(
         base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        base.main()

if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
