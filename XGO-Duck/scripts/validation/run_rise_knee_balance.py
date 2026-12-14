"""Pause only the flexing knee when both knees oppose at the slew limit."""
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

KEY='rise_knee_balance'
STAGE=KEY.replace('_','-')
ROOT=route.ROOT
PLAN=ROOT/'configs/experiments'/(KEY+'.json')
REPORT=ROOT/'records/reports'/STAGE
LOCAL=Path.home()/'XGO-Duck'/'rise-nominal-reserve'
ROLES=(*src.ROLES,'knee-balance')
LABELS={**route.reference.LABELS,ROLES[-1]:'双膝对照'}
FORK=175
END=600

from run_rise_blend_ramp import Blend
from getup_support_credit_device import SolvedFloorLoad
import warp as wp
DECISION=341
SNAP=Path.home()/'XGO-Duck'/STAGE
# Read-only instrumentation for all planned paths. No indices enter the controller.
IDS=[167,223,235,297,346,352,439,465,677,836]

class Taps:
    """Use a separate floor reduction. Never write the native meter or integrate an extra step."""
    def __init__(self,env,term,folder):
        self.env=env;self.term=term;self.folder=folder;self.solve=env.sim.step
        self.meter=SolvedFloorLoad(env,single_foot_minimum=.10,both_feet_minimum=.20)
        self.index=torch.tensor(IDS,device=env.device)
        self.role=None;self.rows={};self.pending=0
        assert env.cfg.decimation==5 and env.step_dt==.02
        np.testing.assert_allclose(env.sim.wp_model.opt.timestep.numpy(),.004,rtol=0,atol=1e-9)
    def push(self,name,arr):
        self.rows.setdefault(name,[]).append(torch.index_select(arr,0,self.index))
    def state(self,prefix):
        data=self.env.sim.wp_data
        for key in ('qvel','qpos','qacc_warmstart','ctrl'):
            self.push(prefix+key,wp.to_torch(getattr(data,key)))
    def load(self,prefix):
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.env.device)),sync_enter=True,sync_exit=True):
            self.meter.capture()
        self.push(prefix+'bw',wp.to_torch(self.meter.normal)/self.meter.weight)
    def start(self,role):
        assert self.role is None
        self.role=role;self.rows={};self.pending=0
    def before(self,k):
        if self.role is None:return
        assert self.pending==5*(k-DECISION)
        self.state('begin_')
        self.load('begin_')
        if k==430:
            self.meter.check()
            packed={tag:torch.stack(v).cpu().numpy() for tag,v in self.rows.items()}
            assert all(np.isfinite(x).all() for x in packed.values())
            np.savez_compressed(self.folder/self.role/'substeps.npz',ids=IDS,**packed)
            print('SUBSTEPS_SAVED',self.role,self.pending,flush=True)
            self.role=None;self.rows={}
    def step(self):
        if self.role is None:return self.solve()
        self.state('pre_')
        self.push('target',self.term._processed_actions)
        out=self.solve()
        self.state('post_')
        for key in ('qacc','qfrc_smooth','qfrc_actuator','qfrc_constraint','solver_niter','nefc'):
            self.push(key,wp.to_torch(getattr(self.env.sim.wp_data,key)))
        self.load('post_')
        self.pending+=1
        if self.pending%50==0:print('SOLVED',self.role,self.pending,flush=True)
        return out

class Transfer(NeckRelease):
    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        k=175+elapsed
        args=(elapsed,qpos,qvel,sensed,previous,feet,head)
        if k>430:return super().step(*args)
        self.replay.audit=None
        # Both arms use the unmodified linear blend. Compute the requested command
        # on the live input before the only intervention; the actor runs exactly once.
        command=super().step(*args)
        sent=command.copy()
        direction=held=0
        entry=self.replay.entry
        if entry is not None and 8<=k-entry<=24:
            dl=float(command[3]-previous[3])
            dr=float(previous[12]-command[12])
            direction=1 if dl>=.03998 and dr<=-.03998 else -1 if dr>=.03998 and dl<=-.03998 else 0
            self.run=self.run+1 if direction and self.last_dir==direction else int(direction!=0)
            self.last_dir=direction
            if self.enabled and self.run>=3 and self.used<2 and not head and min(feet)>=.10:
                joint=3 if direction==1 else 12
                sent[joint]=previous[joint]
                self.used+=1;held=direction
        record=dict(k=int(k),prev=previous.tolist(),sent=sent.tolist(),
                    feet=np.asarray(feet).tolist(),head=bool(head),reference=command.tolist(),
                    direction=direction,streak=self.run,held=held,count=self.used)
        if self.replay.audit is not None:
            linear,alpha,path,stand=self.replay.audit
            assert alpha==linear
            record.update(linear=linear,alpha=alpha,path=path.tolist(),stand=stand.tolist())
        self.records.append(record)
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
                    assert all(z['entry'] is None and k+z['advance']<400 for z in payload['rises'].values())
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
                for world,r in restore().items():
                    r.__class__=Transfer
                    r.replay.__class__=Blend
                    r.replay.smooth=False
                    r.enabled=self.role==ROLES[-1]
                    r.run=r.last_dir=r.used=0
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
        info["purpose"]="双膝反向对照｜"+LABELS.get(values.get('phase'),'共同前段')
        return publish(path,info)
    with patch.object(env.sim,'step',taps.step),patch.object(observer,'publish',correct_title),patch.object(current.support,"ProcessPoolExecutor",workers),patch.object(current.support,"MeasuredRise",current.Rise),patch.object(route.release.recorder,"Composition",Entry),patch.object(route,"PlantedShift",partial(Pivot,observer=observer)),patch.object(route,"ROLES",ROLES):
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
    assert project['goal_execution']['rise_knee_height']['status']=='analyzed'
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
        entry_capture=dict(control=FORK,roles=ROLES,score_from=FORK+1,study='original twice and one knee reversal pause from control 341'))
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

    cfg['knee_balance']=dict(fork=DECISION,duration=25,first=8,last=24,streak=3,limit=2,amplitude=.03998,min_load=.10,score_from=342)
    for f in (ROOT/'scripts/training/getup_support_credit_device.py',ROOT/'records/experiments/rise-knee-balance/run.sh',ROOT/'configs/experiments/rise_knee_height.json',ROOT/'records/reports/rise-knee-height/history.csv',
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
