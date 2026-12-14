"""Paired nominal rise test with a single mirrored hip pitch sum constraint."""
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

KEY='rise_pitch_sum'
STAGE=KEY.replace('_','-')
ROOT=route.ROOT
PLAN=ROOT/'configs/experiments'/(KEY+'.json')
REPORT=ROOT/'records/reports'/STAGE
LOCAL=Path.home()/'XGO-Duck'/'rise-nominal-reserve'
ROLES=(*src.ROLES,'pitch-sum')
LABELS={**route.reference.LABELS,ROLES[-1]:'双髋俯仰目标和限制'}
FORK=175
END=600

from run_rise_hip_slew import Trace

class PitchBound(Trace):
    """Constrain one scalar in mirrored joint coordinates only after full handoff."""
    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        y=super().step(elapsed,qpos,qvel,sensed,previous,feet,head)
        k=int(175+elapsed)
        if self.replay.entry is None or not 24<=k-self.replay.entry<=64:return y
        axes=[2,11]
        assert [self.config['names'][i] for i in axes]==['left_hip_pitch','right_hip_pitch']
        x=y[axes].astype(float);p=previous[axes].astype(float);lim=self.config['limits'][axes]
        lo=np.maximum(p-.04,lim[:,0]);hi=np.minimum(p+.04,lim[:,1])
        # The closest feasible sum may still exceed 0.45 if the previous step was outside.
        total=np.clip(np.clip(x.sum(),-.45,.45),lo.sum(),hi.sum())
        left=np.clip(x[0]+.5*(total-x.sum()),max(lo[0],total-hi[1]),min(hi[0],total-lo[1]))
        original=y.copy()
        if abs(x.sum())>.45:y[axes]=[left,total-left]
        assert np.max(abs(y-previous))<=.040002
        self.edits.append(dict(k=k,offset=int(k-self.replay.entry),before=original.tolist(),
                               after=y.tolist(),previous=previous.tolist()))
        if 330<=k<=430:self.trace[-1]['sent']=y.tolist()
        return y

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
                with patch.object(current.support,'MeasuredRise',{ROLES[-1]:PitchBound}.get(self.folder.parent.name,Trace)):
                    return super().__call__(env,k,action,previous,meter)
            result=super().__call__(env,k,action,previous,meter)
            if 330<=k<=430 and self.rises:
                # Read the exact existing force reduction, no extra forward solve or sensor call.
                ids=sorted(self.rises)
                weights=current.support.wp.to_torch(meter.normal)[:,1:4]/meter.weight
                self.load_rows.append(dict(k=int(k),ids=ids,loads=weights[ids].cpu().numpy().tolist()))
            return result
        def save(self):
            super().save()
            route.write(self.folder/'slew.json',{str(w):r.edits for w,r in self.rises.items()})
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
        info["purpose"]="标称摩擦双髋俯仰对照｜"+LABELS.get(values.get('phase'),'共同前段')
        return publish(path,info)
    with patch.object(observer,'publish',correct_title),patch.object(current.support,"ProcessPoolExecutor",workers),patch.object(current.support,"MeasuredRise",current.Rise),patch.object(route.release.recorder,"Composition",Entry),patch.object(route,"PlantedShift",partial(Pivot,observer=observer)),patch.object(route,"ROLES",ROLES):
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
        for f in ("slew.json","support.json","wait-event.json","measured-entry.npz","measured-selection.json","dwell-events.json","live-standing-handoffs.json","measured-targets.npz"):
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
    assert project['goal_execution']['rise_late_window']['status']=='reviewed'
    assert project['staged_training_request']['current_stage']==STAGE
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
        entry_capture=dict(control=FORK,roles=ROLES,score_from=FORK+1,study='original twice, hip pitch sum only'))
    cfg['solver_comparison']['maximum_solver_launches']=500+len(ROLES)*route.matched.solve_count(END)
    for key,field in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
        slots=cfg[key][field]
        for role in ROLES[2:]:slots[role]=slots[ROLES[0]]
    cfg['standing_pair']['roles']=list(ROLES)
    for f in [Path(__file__).resolve(),ROOT/node['protocol'],ROOT/'records/experiments'/STAGE/'protocol.md',
              ROOT/'records/experiments/rise-tail-balance/test.json',*[Path(__file__).with_name(name+'.py') for name in
              ['worker_rise_nominal_resume','capture_online_handoff_snapshot','getup_disk_fork','compare_rise_tail_balance',
               'plan_measured_getup_path','test_standing_transfer_repeatability','trace_rise_tail_balance']]]:
        cfg['references'][route.rel(f)]=route.sha(f)

    cfg['pitch_sum']=dict(joints=['left_hip_pitch','right_hip_pitch'],start=24,end=64,max_abs_sum=.45,step_limit=.04)
    for f in (ROOT/'records/experiments/rise-pitch-sum/run.sh',ROOT/'configs/experiments/rise_return_axes.json',ROOT/'records/reports/rise-return-axes/paths.npz',
              *[Path(__file__).with_name(name+'.py') for name in ('run_rise_hip_slew','check_getup_early_settled_dwell','getup_measured_route_control','run_online_second_dwell_route')]):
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
