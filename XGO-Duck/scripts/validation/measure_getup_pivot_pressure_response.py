"""Measure physical get-up response of scenes 223 and 428 in two current controller repetitions."""
from collections import defaultdict
from getup_contact_centers import centers
import csv
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import warp as wp
import run_getup_guidance_full_route as route

KEY = 'getup_pivot_pressure_response'
STAGE = KEY.replace('_','-')
ROOT = route.ROOT
PLAN = ROOT/'configs/experiments'/f'{KEY}.json'
REPORT = ROOT/'records/reports'/STAGE
START, END = 175, 326


def collect(env, plan, actors, folder, observer, watch, ledger):
    worlds = [223, 428]
    fields = defaultdict(list)
    clock = route.release.ReleaseClock
    base = route.release.recorder.Composition
    ids = torch.tensor(worlds,device=env.device)
    meter = route.SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
    labels = plan['walking']['joint_names']
    actuator, = env.scene['robot'].actuators
    motors = actuator._global_ctrl_ids[[list(actuator._target_names).index(n) for n in labels]]
    moment_buffer=wp.zeros((2,3,3),dtype=float,device=meter.device)
    trunk=env.sim.mj_model.body('robot/trunk_base').id
    current = {}
    def record(key,x):
        fields[key].append(x.detach().cpu().numpy().copy())
    class Targets(base):
        def apply(self,term,previous,k,action):
            super().apply(term,previous,k,action)
            if START <= k < END:
                current.update(control=k,target=term._processed_actions[ids].clone())
    class Measures(clock):
        def __init__(self,*args):
            super().__init__(*args)
            original = self.solve
            def measured():
                original()
                k=self.env.common_step_counter
                if START<=k<END and current.get('control')==k:
                    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                        meter.capture()
                        moments=centers(meter,worlds,moment_buffer)
                    channels=wp.to_torch(meter.normal)[ids,1:4]
                    torch.testing.assert_close(moments[:,:,0],channels,atol=.001,rtol=1e-4)
                    record('contact_moments',moments)
                    record('center_of_mass',env.sim.data.subtree_com[ids,trunk])
                    fields['role'].append(self.role)
                    fields['control'].append(k)
                    data=env.sim.data
                    for name,value in [('time',data.time[ids]),('target',current['target']),('motor_ctrl',data.ctrl[ids][:,motors]),('torque',data.actuator_force[ids][:,motors]),('qpos',data.qpos[ids]),('qvel',data.qvel[ids]),('load_bw',wp.to_torch(meter.normal)[ids]/meter.weight)]:
                        record(name,value)
            self.solve=measured
    with patch.object(route.release,'ReleaseClock',Measures),patch.object(route.release.recorder,'Composition',Targets):
        route.collect(env,plan,actors,folder,observer,watch,ledger)
    meter.check()
    for role in route.ROLES:
        controls=np.array(fields['control'])[np.array(fields['role'])==role]
        assert set(controls)==set(range(START,END)) and min(np.unique(controls,return_counts=True)[1])>=5
    for key in fields.keys()-{'role'}:
        assert np.isfinite(np.asarray(fields[key])).all(),key
    path=folder/'pivot-pressure.npz'
    np.savez_compressed(path,worlds=worlds,joint_names=labels,load_channels=['ground','head','left_foot','right_foot'],**fields)
    ledger['entry_response_sha256']=route.sha(path)
    print('PIVOT_PRESSURE_RESPONSE',len(worlds),len(fields['control']),route.sha(path),flush=True)


def main():
    project=route.read(route.PROJECT)
    if not PLAN.exists():
        prev=project['goal_execution'][route.KEY]
        plan=route.read(route.PLAN,prev['protocol_sha256'])
        assert prev['status']=='reviewed' and not prev['both_repeats_passed']
        plan['composition']['maximum_controls']=END
        cap=100+len(route.ROLES)*(END-100)
        plan.update(stage=STAGE,record='records/evaluations/'+STAGE,maximum_unique_controls=cap,
                    maximum_physics_substeps=cap*5,maximum_control_transitions=cap*896)
        plan['environment']['run_id']=STAGE
        plan['measurement']=dict(worlds=[223,428],start_control=START,end_control_exclusive=END,unchanged_controller=True,minimum_physics_samples_per_control=5)
        plan['solver_comparison']['maximum_solver_launches']=500+len(route.ROLES)*route.matched.solve_count(END)
        for p in (Path(__file__).resolve(),ROOT/'records/reports/getup-223-428-load-response/endpoint-recheck.csv', Path(__file__).with_name('getup_contact_centers.py')):
            plan['references'][route.rel(p)]=route.sha(p)
        REPORT.mkdir(exist_ok=True);route.write(PLAN,plan)
        project['goal_execution'][KEY]=dict(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,project)
    cfg=route.read(PLAN)
    with (patch.multiple(route.driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT/'formal-observer',ROLES=route.ROLES,collect=collect),
          patch.multiple(route.parent,config=route.release.base.configured,PLAN=PLAN,RecordedObserver=route.matched.forward.RetryObserver),
          patch.multiple(route.matched,KEY=KEY,STAGE=STAGE,ROLES=route.ROLES,PLAN=PLAN,REPORT=REPORT,REFERENCES=route.ROLES,CANDIDATES=(),MODEL_SLOTS=cfg['getup_weight_comparison']['model_by_role'],LABELS=route.reference.LABELS),
          patch.multiple(route.cross,ROLES=route.ROLES,ROLL_BY_ROLE=cfg['cross_comparison']['roll_by_role']),
          patch.object(route.release.comparison.feedback,'components',route.driver.isolated_components)):
        route.driver.sample()


if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
