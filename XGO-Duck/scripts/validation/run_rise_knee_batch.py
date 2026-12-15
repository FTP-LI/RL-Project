"""Compare the original and the paired knee target admission on a common 896-world restore."""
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

KEY='rise_knee_batch'
STAGE=KEY.replace('_','-')
ROOT=route.ROOT
PLAN=ROOT/'configs/experiments'/(KEY+'.json')
REPORT=ROOT/'records/reports'/STAGE
LOCAL=Path.home()/'XGO-Duck'/'rise-nominal-reserve'
ROLES=(*src.ROLES,'phase-a','phase-b')
LABELS={**route.reference.LABELS,'phase-a':'双膝交接甲','phase-b':'双膝交接乙'}
FORK=175
END=600

from check_getup_early_settled_dwell import Replay
from run_rise_knee_phase import KneeReplay

class LivePhase(Replay):
    """Recreate the local snapshot trigger online. No world IDs or future observations."""
    def step(self,w,k,short,path,q,v,sensed,prev,feet,head):
        self.support=(getattr(self,'support',[])+[float(min(feet))])[-5:]
        g=sensed[3:6].astype(float)
        self.outside=(getattr(self,'outside',[])+[bool(-g[2]<np.linalg.norm(g)*np.cos(np.deg2rad(15)))])[-3:]
        gate=self.r['gate']
        norm=np.linalg.norm(sensed[3:6])
        valid=(k+short>=400 and not head and min(feet)>=gate['min_foot_bw'] and q[2]>=gate['min_height_m']
               and norm>0 and -sensed[5]>=norm*np.cos(np.deg2rad(gate['tilt_deg'])) and np.linalg.norm(sensed[:3])<=gate['speed_rad_s'])
        if valid and not hasattr(self,'start'):
            assert len(self.support)==5 and len(self.outside)==3
            self.start=k
            self.enabled=all(self.outside) and min(self.support)<.40
            self.cap=10
            self.minimum=np.deg2rad(36.)
            self.deferred=bool(self.enabled and np.mean(np.abs(prev[[3,12]]).astype(float))<self.minimum)
        handler=KneeReplay.step if getattr(self,'enabled',False) else Replay.step
        return handler(self,w,k,short,path,q,v,sensed,prev,feet,head)

class Trace(NeckRelease):
    guarded=False
    def __init__(self,*args):
        super().__init__(*args)
        if self.guarded:
            self.replay=LivePhase(self.config)
        self.reference=NeckRelease(*args)
        self.event=[];self.trace=[]
    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        args=(elapsed,qpos,qvel,sensed,previous,feet,head)
        # The shadow runs up to the original handoff on this exact arm, never after state divergence.
        before=self.reference.replay.entry
        if before is None:original=self.reference.step(*args)
        sent=super().step(*args)
        if before is None:
            if self.reference.replay.entry is None:
                assert self.replay.entry is None
                np.testing.assert_array_equal(original,sent)
            else:
                k=175+elapsed
                assert self.reference.replay.entry==k
                tilt=float(np.degrees(np.arccos(np.clip(1-2*np.square(qpos[4:6].astype(float)).sum(),-1,1))))
                deferred=self.replay.entry is None
                assert deferred==bool(self.guarded and self.replay.deferred)
                if not deferred:np.testing.assert_array_equal(original,sent)
                self.event.append(dict(k=int(k),tilt=tilt,deferred=deferred,normal=original.tolist(),sent=sent.tolist()))
        k=175+elapsed
        if 330<=k<=430:
            active=self.replay.entry is not None
            self.trace.append(dict(k=int(k),feet=np.asarray(feet).tolist(),head=bool(head),active=active,
                history=self.replay.history.tolist(),previous=previous.tolist(),sent=sent.tolist()))
        return sent

class GuardedRise(Trace):
    guarded=True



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
                self.load_rows=[]
                role=self.folder.parent.name
                cls=GuardedRise if role.startswith('phase-') else Trace
                with patch.object(current.support,'MeasuredRise',cls):
                    return super().__call__(env,k,action,previous,meter)
            result=super().__call__(env,k,action,previous,meter)
            if 330<=k<=430 and self.rises:
                # Read the exact existing force reduction, no extra forward solve or sensor call.
                ids=sorted(self.rises)
                weights=current.support.wp.to_torch(meter.normal)[:,1:4]/meter.weight
                rings=env.observation_manager._group_obs_term_delay_buffer['actor']
                ages=torch.stack([rings[tag]._current_lags[ids] for tag in ('base_ang_vel','projected_gravity')],-1)
                self.load_rows.append(dict(k=int(k),ids=ids,loads=weights[ids].cpu().numpy().tolist(),
                                           ages=ages.cpu().numpy().tolist()))
            return result
        def save(self):
            super().save()
            route.write(self.folder/'support.json',dict(loads=self.load_rows,traces={str(w):r.trace for w,r in self.rises.items()}))
            route.write(self.folder/'wait-event.json',{str(w):r.event for w,r in self.rises.items()})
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
    publish=observer.publish
    def correct_title(path,values):
        info=dict(values)
        info["purpose"]="双膝交接全批复验｜"+LABELS.get(values.get('phase'),'共同前段')
        return publish(path,info)
    with patch.object(observer,'publish',correct_title),patch.object(current.support,"ProcessPoolExecutor",workers),patch.object(current.support,"MeasuredRise",current.Rise),patch.object(route.release.recorder,"Composition",Entry),patch.object(route,"PlantedShift",partial(Pivot,observer=observer)),patch.object(route,"ROLES",ROLES):
        route.collect(env,cfg,actors,folder,observer,watch,ledger)
    assert len(proofs)==len(ROLES) and all(t==proofs[ROLES[0]] for t in proofs.values())
    anchor=folder.parent/'rise-nominal-reserve/selected-first/pivot-journal/measured-entry.npz'
    with np.load(anchor) as ref:
        for role in ROLES:
            with np.load(folder/role/'pivot-journal/measured-entry.npz') as now:
                for key in ['worlds','qpos','mode','previous']:
                    np.testing.assert_array_equal(now[key],ref[key])
    ledger.update(early_restore=proofs,handoff_sha256=route.sha(receipt))
    for role,b in ledger["branches"].items():
        p=folder/role/"pivot-journal"
        for f in ("support.json","wait-event.json","measured-entry.npz","measured-selection.json","dwell-events.json","live-standing-handoffs.json","measured-targets.npz"):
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
    assert project['goal_execution'][KEY]['status']=='planned'
    assert route.sha(ROOT/'records/experiments'/STAGE/'protocol.md')==project['goal_execution'][KEY]['protocol_sha256']
    assert project['goal_execution']['rise_readiness_signal']['status'] in ('recounted','reviewed')
    assert project['goal_execution']['route_lag_full']['status']=='reviewed'
    decision=route.read(ROOT/'records/reports/rise-knee-phase/decision.json',project['goal_execution']['rise_knee_phase']['decision_sha256'])
    assert decision['eligible_for_full_recheck'] and len(decision['gains'])>=2 and not decision['losses']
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
        entry_capture=dict(control=FORK,roles=ROLES,score_from=FORK+1,study='two originals plus two knee-phase comparisons'))
    cfg['solver_comparison']['maximum_solver_launches']=500+len(ROLES)*route.matched.solve_count(END)
    for key,field in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
        slots=cfg[key][field]
        for arm in ROLES[2:]:slots[arm]=slots[ROLES[0]]
    cfg['standing_pair']['roles']=list(ROLES)
    for f in [Path(__file__).resolve(),ROOT/node['protocol'],ROOT/'records/experiments'/STAGE/'protocol.md',
              ROOT/'records/experiments/rise-tail-balance/test.json',*[Path(__file__).with_name(name+'.py') for name in
              ['worker_rise_nominal_resume','capture_online_handoff_snapshot','getup_disk_fork','compare_rise_tail_balance',
               'plan_measured_getup_path','test_standing_transfer_repeatability','trace_rise_tail_balance']]]:
        cfg['references'][route.rel(f)]=route.sha(f)

    cfg['phase_rule']=dict(degrees=36.,max_wait=10,threshold_bw=.4,min_load_samples=5,tilt_deg=15,angle_samples=3)
    for f in (ROOT/'records/reports/rise-knee-phase/decision.json',ROOT/'records/reports/rise-knee-phase/pairs.csv',
              ROOT/'configs/experiments/rise_knee_phase.json',ROOT/'records/experiments/rise-knee-batch/run.sh',
              *[Path(__file__).with_name(name+'.py') for name in ('check_getup_early_settled_dwell','getup_measured_route_control','run_online_second_dwell_route','run_rise_knee_phase','schedule_rise_pivot_contact')]):
        cfg['references'][route.rel(f)]=route.sha(f)
    prior=ROOT/'records/evaluations/rise-nominal-reserve'
    for f in [prior/'handoff.json',prior/'selected-first/pivot-journal/measured-entry.npz',*sorted((prior/'sole-pairs').glob('*'))]:
        cfg['references'][route.rel(f)]=route.sha(f)
    cfg['floor']=dict(tilt_deg=15,samples=3,fixed=[152,176,223,297,404,428,439,677],
                      observed_outside_fixed=[167,346,352,465],paired=True)
    assert len(ROLES)==4 and cap==2100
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
