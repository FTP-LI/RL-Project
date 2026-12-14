"""Delay standing entry only until three consecutive head-free samples after path clock 400."""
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

KEY='rise_head_free_streak'
STAGE=KEY.replace('_','-')
ROOT=route.ROOT
PLAN=ROOT/'configs/experiments'/(KEY+'.json')
REPORT=ROOT/'records/reports'/STAGE
LOCAL=Path.home()/'XGO-Duck'/'rise-nominal-reserve'
ROLES=(*src.ROLES,'head-free')
LABELS={**route.reference.LABELS,ROLES[-1]:'连续离地'}
FORK=175
END=600

from run_rise_blend_ramp import Blend
from run_rise_knee_balance import Taps,IDS
import run_rise_knee_balance as solver_trace
DECISION=342
SNAP=Path.home()/'XGO-Duck'/STAGE

class HeadGate(Blend):
    def step(self,w,k,short,path,q,v,sensed,prev,feet,head):
        # The inherited blend checks head only in its admission condition. All other
        # protections (including hip and neck) still receive the real contact flag.
        if self.entry is None:
            self.free=self.free+1 if k+short>=400 and not head else 0
        veto=self.enabled and self.entry is None and self.free<3
        return super().step(w,k,short,path,q,v,sensed,prev,feet,head or veto)

class Transfer(NeckRelease):
    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        k=175+elapsed
        args=(elapsed,qpos,qvel,sensed,previous,feet,head)
        self.replay.audit=None
        ref=self.shadow.step(*args) if self.shadow is not None else None
        sent=super().step(*args)
        if k<=430:
            row=dict(k=int(k),prev=previous.tolist(),sent=sent.tolist(),clock=int(k+self.advance),
                feet=np.asarray(feet).tolist(),head=bool(head),free=int(self.replay.free),
                reference=ref.tolist() if ref is not None else None,
                base_entry=self.shadow.replay.entry if self.shadow is not None else None,
                entry=self.replay.entry)
            if self.replay.audit is not None:
                linear,alpha,path,stand=self.replay.audit
                row.update(linear=linear,alpha=alpha,path=path.tolist(),stand=stand.tolist())
            if self.shadow is not None and self.shadow.replay.audit is not None:
                _,_,path,stand=self.shadow.replay.audit
                row.update(base_path=path.tolist(),base_stand=stand.tolist())
            self.records.append(row)
        # Until this point shadow and live decisions share the same history.
        if self.shadow is not None and self.shadow.replay.entry is not None:
            self.shadow=None
        return sent

def collect(env,cfg,actors,folder,observer,watch,ledger):
    roles=iter(ROLES);proofs={};same={}
    term=env.action_manager.get_term("joint_pos")
    taps=Taps(env,term,folder)
    state=LOCAL/"physical.pt.gz";memory=LOCAL/"paths.pt"
    receipt=folder/"handoff.json"
    class Pivot(current.Record):
        def __call__(self,env,k,action,previous,meter):
            # Before restoration the repeat has no independent path solver. Its prefix is excluded.
            if self.folder.parent.name!=ROLES[0] and k<FORK:return None
            if k==FORK:
                self.load_rows=[]
                with patch.object(current.support,'MeasuredRise',NeckRelease):
                    return super().__call__(env,k,action,previous,meter)
            result=super().__call__(env,k,action,previous,meter)
            if DECISION<=k<=430 and self.rises:
                # Read the exact existing force reduction, no extra forward solve or sensor call.
                ids=sorted(self.rises)
                weights=current.support.wp.to_torch(meter.normal)[:,1:4]/meter.weight
                self.load_rows.append(dict(k=int(k),ids=ids,loads=weights[ids].cpu().numpy().tolist()))
            return result
        def save(self):
            super().save()
            route.write(self.folder/'confirmation.json',{str(w):r.records for w,r in self.rises.items()})
            route.write(self.folder/'support.json',dict(loads=self.load_rows))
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
            if k==DECISION:
                gpu=gpu_sample()
                cap=int((gpu['total_mib']*cfg['composition']['observer']['gpu_memory_fraction_limit']-gpu['used_mib'])*1024**2)
                fork=base.StandingFork(env,self,actors['getup'],cap)
                phys=SNAP/'physical.pt.gz';mem=SNAP/'paths.pt';receipt2=folder/'decision.json'
                if self.role==ROLES[0]:
                    SNAP.mkdir(exist_ok=False)
                    payload=extra(self.pivot)
                    assert len(payload['rises'])==10
                    assert all(z['entry'] is None and k+z['advance']<=400 for z in payload['rises'].values())
                    # The earlier snapshots preceded neck release. This snapshot must retain its clock.
                    payload['lift']={w:int(r.first_lift) for w,r in self.pivot.rises.items() if hasattr(r,'first_lift')}
                    torch.save(payload,mem)
                    obj=dict(control=k,proof=fork.restore(),sha256=save_fork(fork,phys),
                             paths_sha256=route.sha(mem),memory=digest(signature(payload)),worlds=sorted(map(int,payload['rises'])))
                    route.write(receipt2,obj)
                obj=route.read(receipt2)
                assert obj['paths_sha256']==route.sha(mem)
                payload=torch.load(mem,weights_only=False,map_location=env.device)
                assert digest(signature(payload))==obj['memory']
                def restore():
                    put(self.pivot,{key:val for key,val in payload.items() if key!='lift'})
                    for w,v in payload['lift'].items():self.pivot.rises[w].first_lift=v
                    check=extra(self.pivot)
                    check['lift']={w:int(r.first_lift) for w,r in self.pivot.rises.items() if hasattr(r,'first_lift')}
                    assert digest(signature(check))==obj['memory']
                    return self.pivot.rises
                shadows=restore()
                for world,r in restore().items():
                    r.__class__=Transfer
                    r.replay.__class__=HeadGate
                    r.replay.smooth=False
                    r.replay.enabled=self.role==ROLES[-1]
                    r.replay.free=0
                    r.shadow=shadows[world]
                    r.shadow.replay.__class__=Blend
                    r.shadow.replay.smooth=False
                    r.shadow.replay.audit=None
                    r.records=[]
                    assert r.config['names'][3]=='left_knee' and r.config['names'][12]=='right_knee'
                assert sorted(self.pivot.rises)==IDS
                proof=load_fork(fork,phys,obj['sha256'])
                assert proof==obj['proof'] and proof['physical']['counters']==[k,5*k]
                sensed.copy_(env.obs_buf['actor']);previous.copy_(term.previous_target)
                same[self.role]=dict(physical=proof,planner=obj['memory'])
                print('DECISION_RESTORED',self.role,proof['physical']['state_sha256'],flush=True)
                taps.start(self.role)
            taps.before(k)
            return super().action(k,sensed,previous)
    from concurrent.futures import ThreadPoolExecutor
    def workers(max_workers,mp_context):
        return ThreadPoolExecutor(max_workers=3)
    publish=observer.publish
    def correct_title(path,values):
        info=dict(values)
        info["purpose"]="连续离地交接｜"+LABELS.get(values.get('phase'),'共同前段')
        return publish(path,info)
    with patch.object(solver_trace,'DECISION',DECISION),patch.object(env.sim,'step',taps.step),patch.object(observer,'publish',correct_title),patch.object(current.support,"ProcessPoolExecutor",workers),patch.object(current.support,"MeasuredRise",current.Rise),patch.object(route.release.recorder,"Composition",Entry),patch.object(route,"PlantedShift",partial(Pivot,observer=observer)),patch.object(route,"ROLES",ROLES):
        route.collect(env,cfg,actors,folder,observer,watch,ledger)
    assert taps.role is None and len(proofs)==3 and all(t==proofs[ROLES[0]] for t in proofs.values())
    assert len(same)==3 and all(v==same[ROLES[0]] for v in same.values())
    ledger.update(decision_restore=same,decision_sha256=route.sha(folder/'decision.json'))
    anchor=folder.parent/'rise-nominal-reserve/selected-first/pivot-journal/measured-entry.npz'
    with np.load(anchor) as ref:
        for role in ROLES:
            with np.load(folder/role/'pivot-journal/measured-entry.npz') as now:
                for key in ['worlds','qpos','mode','previous']:
                    np.testing.assert_array_equal(now[key],ref[key])
    ledger.update(early_restore=proofs,handoff_sha256=route.sha(receipt))
    for role,b in ledger["branches"].items():
        p=folder/role/"pivot-journal"
        b["substeps"]=route.sha(p.parent/"substeps.npz")
        for f in ("confirmation.json","support.json","measured-entry.npz","measured-selection.json","dwell-events.json","live-standing-handoffs.json","measured-targets.npz"):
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
    assert project['goal_execution']['stand_velocity_counts']['status']=='reviewed'
    assert project['staged_training_request']['current_stage']==STAGE
    assert project['goal_execution']['route_lag_full']['status']=='reviewed'
    assert LOCAL.exists() and not PLAN.exists() and not SNAP.exists()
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
        entry_capture=dict(control=FORK,roles=ROLES,score_from=FORK+1,study='two unchanged repeats and one head-free confirmation at standing admission, from control 342'))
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

    cfg['head_free']=dict(fork=DECISION,clock=400,duration=25,count=3,score_from=343)
    for f in (ROOT/'scripts/training/getup_support_credit_device.py',ROOT/'records/experiments/rise-head-free-streak/run.sh',ROOT/'records/experiments/rise-count-onset/protocol.md',ROOT/'scripts/validation/run_rise_knee_balance.py',
              *[Path(__file__).with_name(name+'.py') for name in ('run_rise_blend_ramp','run_rise_hip_slew','check_getup_early_settled_dwell','getup_measured_route_control','run_online_second_dwell_route')]):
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
