"""Single-coordinate feedback during the standing handoff. Use the unchanged snapshot recorder."""
from pathlib import Path
import fcntl
from unittest.mock import patch
import numpy as np,torch
import run_rise_head_free_streak as prior
from run_rise_blend_ramp import Blend,td
from test_standing_transfer_repeatability import NeckRelease
from standing_yaw_damping import correction
from run_rise_head_free_streak import route,current,base,paired_plan,src
KEY='rise_pitch_memory'
STAGE=KEY.replace('_','-')
ROOT=route.ROOT
PLAN=ROOT/'configs/experiments'/(KEY+'.json')
REPORT=ROOT/'records/reports'/STAGE
LOCAL=prior.LOCAL
ROLES=(*src.ROLES,'pitch-memory')
LABELS={**route.reference.LABELS,ROLES[-1]:'左髋记忆'}
FORK,END,DECISION=175,600,342
SNAP=Path.home()/'XGO-Duck'/STAGE

class PitchFeedback(Blend):
    def step(self,w,k,short,path,q,v,sensed,prev,feet,head):
        # No extra wait: Blend keeps its native one-sample head/feet gate.
        self.before=None
        if self.entry is None:
            self.free=self.free+1 if k+short>=400 and not head else 0
        elif 1<=k-self.entry<25:
            r=self.r
            assert r['names'][2]=='left_hip_pitch' and r['names'][11]=='right_hip_pitch'
            x=sensed.copy()
            x[6:20]+=r['home']-r['stand'];x[34:48]=self.history;x[48:]=0.
            original=r['actor'](td('actor',torch.from_numpy(x[None])))[0].detach().numpy()
            self.before=(x,r['stand']+original)
            if self.enabled:
                # Only this input changes. Previous command, not measured angle.
                self.history=self.history.copy()
                self.history[2]=prev[2]-r['stand'][2]
        return super().step(w,k,short,path,q,v,sensed,prev,feet,head)

class MemoryTransfer(NeckRelease):
    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        self.replay.audit=None
        self.shadow=None
        k=175+elapsed
        sent=super().step(elapsed,qpos,qvel,sensed,previous,feet,head)
        if k>430:return sent
        row=dict(k=int(k),prev=previous.tolist(),sent=sent.tolist(),clock=int(k+self.advance),
            feet=np.asarray(feet).tolist(),head=bool(head),free=int(self.replay.free),
            reference=None,base_entry=None,entry=self.replay.entry)
        if self.replay.audit is not None:
            linear,alpha,path,stand=self.replay.audit
            row.update(linear=linear,alpha=alpha,path=path.tolist(),stand=stand.tolist())
            if self.replay.before is not None:
                x,original=self.replay.before
                limits=self.config['limits']
                # Project the unmodified output from this very packet, including the existing hip correction.
                ref=previous+np.clip(np.clip(path+alpha*(original-path),*limits.T)-previous,-.04,.04)
                if not head and min(feet)>=.10:
                    rate=(-sensed[5]*sensed[1]+sensed[4]*sensed[2])/max(1e-6,np.hypot(sensed[4],sensed[5]))
                    dest=np.clip(ref[11]+correction(rate,.02),*limits[11])
                    ref[11]=previous[11]+np.clip(dest-previous[11],-.04,.04)
                if not self.replay.enabled:np.testing.assert_allclose(ref,sent,atol=2e-6,rtol=0)
                row.update(base_entry=k,reference=ref.tolist(),base_path=path.tolist(),
                           base_stand=original.tolist(),packet=x.tolist())
        self.records.append(row)
        return sent

def collect(env,cfg,actors,folder,observer,watch,ledger):
    publish=observer.publish
    def rename(path,values):
        values=dict(values)
        values['purpose']=values.get('purpose','').replace('连续离地交接','左髋俯仰记忆')
        return publish(path,values)
    with patch.object(observer,"publish",rename),patch.multiple(prior,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,
                        LABELS=LABELS,SNAP=SNAP,HeadGate=PitchFeedback,Transfer=MemoryTransfer):
        return prior.collect(env,cfg,actors,folder,observer,watch,ledger)

def main():
    project=route.read(route.PROJECT)
    assert not project['staged_training_request']['simulation_running']
    assert not any(project['staged_training_request'][k] for k in ('learning_running','deployment_authorized_now'))
    assert project['goal_execution']['rise_pitch_feedback']['status']=='reviewed'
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
        entry_capture=dict(control=FORK,roles=ROLES,score_from=FORK+1,study='two unchanged repeats and one pitch feedback arm after standing admission, from control 342'))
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

    cfg['pitch_memory']=dict(fork=DECISION,clock=400,duration=25,offsets=[1,24],history_index=36,score_from=343)
    for f in (ROOT/'scripts/training/getup_support_credit_device.py',ROOT/'records/experiments/rise-pitch-memory/run.sh',ROOT/'records/experiments/rise-pitch-feedback/protocol.md',ROOT/'records/reports/rise-pitch-feedback/paths.csv',ROOT/'scripts/validation/run_rise_head_free_streak.py',ROOT/'scripts/validation/standing_yaw_damping.py',ROOT/'scripts/validation/run_rise_knee_balance.py',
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
