"""Read the two locked candidate replays at solver exit without changing actions or calling forward."""
from pathlib import Path
from unittest.mock import patch
import fcntl,shutil
import numpy as np
import torch
import warp as wp
import run_rise_knee_batch as source
from getup_floor_wrench_trace import capture

route=source.route
KEY='rise_turn_wrench'
STAGE=KEY.replace('_','-')
PLAN=route.ROOT/'configs/experiments'/(KEY+'.json')
REPORT=route.ROOT/'records/reports'/STAGE
ROLES=('phase-a','phase-b')
IDS=[297,677,439,465]
FIRST,LAST=340,403

def collect(env,cfg,actors,folder,observer,watch,ledger):
    meter=route.SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
    device=meter.device
    lookup=np.full(env.num_envs,-1,dtype=np.int32);lookup[IDS]=np.arange(len(IDS))
    selected=wp.array(lookup,dtype=int,device=device)
    trunk=env.sim.mj_model.body('robot/trunk_base').id
    feet=[int(env.sim.mj_model.jnt_bodyid[j]) for j in (5,14)]
    counts=wp.zeros(len(IDS),dtype=int,device=device)
    fields=wp.zeros((len(IDS),64,10),dtype=float,device=device)
    logs={}
    class Measures(route.release.ReleaseClock):
        def __init__(self,*args):
            super().__init__(*args)
            solve=self.solve
            def measured():
                k=env.common_step_counter
                if not FIRST<=k<LAST or self.role not in ROLES:return solve()
                data=env.sim.data
                before=data.time[IDS].clone()
                q0=data.qpos[IDS].clone();v0=data.qvel[IDS].clone()
                result=solve()
                d=env.sim.wp_data;c=d.contact
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                    counts.zero_();fields.zero_();meter.capture()
                    wp.launch(capture,dim=meter.capacity,inputs=[env.sim.wp_model.opt.cone,meter.floor,d.nacon,c.geom,c.worldid,
                        meter.kinds,selected,c.frame,c.pos,c.friction,c.dim,c.efc_address,d.efc.force,d.njmax,counts,fields],device=device)
                logs.setdefault(self.role,[]).append((k,data.time[IDS]-before,wp.to_torch(counts).clone(),wp.to_torch(fields).clone(),
                    wp.to_torch(meter.normal)[IDS],wp.to_torch(d.subtree_com)[IDS,trunk],q0,v0,data.qpos[IDS],data.qvel[IDS],
                    wp.to_torch(d.qfrc_constraint)[IDS,:6],wp.to_torch(d.xmat)[IDS][:,feet],data.ctrl[IDS]))
                return result
            self.solve=measured
    with patch.object(route.release,'ReleaseClock',Measures):
        source.collect(env,cfg,actors,folder,observer,watch,ledger)
    meter.check()
    for role,records in logs.items():
        control,*columns=zip(*records)
        arr=dict(zip(('dt','count','contacts','normal','com','q','v','q1','v1','constraint','feet_rotation','motor'),
                     [torch.stack(u).cpu().numpy() for u in columns],strict=True))
        f=folder/role/'standing-wrench.npz'
        np.savez_compressed(f,worlds=IDS,control=control,**arr)
        ledger['branches'][role]['standing_wrench_sha256']=route.sha(f)
        np.testing.assert_array_equal(control,np.repeat(np.arange(FIRST,LAST),5))
        assert arr['count'].max()<=64 and np.isfinite(arr['contacts']).all()
        np.testing.assert_allclose(arr['dt'],.004,atol=2e-6,rtol=0)
        np.testing.assert_allclose(arr['contacts'][:,:,:,6].sum(axis=2),arr['normal'][:,:,0],rtol=2e-4,atol=2e-4)
        print('SOLVED_CONTACTS',role,len(records),flush=True)
    assert set(logs)==set(ROLES)

def main():
    project=route.read(route.PROJECT)
    task=project['staged_training_request']
    assert not any(task[k] for k in ('simulation_running','learning_running','deployment_authorized_now'))
    node=project['goal_execution'][KEY]
    assert node['status']=='planned' and not PLAN.exists() and not (route.ROOT/'records/evaluations'/STAGE).exists()
    assert shutil.disk_usage(route.ROOT).free>2_200_000_000
    exp=route.ROOT/'records/experiments'/STAGE
    assert route.sha(exp/'protocol.md')==node['protocol_sha256']
    old=project['goal_execution'][source.KEY]
    assert old['status']=='reviewed' and not old['eligible_for_route']
    cfg=route.read(route.ROOT/old['protocol'],old['protocol_sha256'])
    assert cfg['composition']['foot_friction']==1 and cfg['environment']['seed']==1257 and cfg['phase_rule']['degrees']==36
    assert tuple(cfg['standing_pair']['roles'][2:])==ROLES and source.LOCAL.exists()
    for k,v in cfg['references'].items():assert route.sha(route.ROOT/k)==v,k
    for f in [Path(__file__).resolve(),Path(__file__).with_name('getup_floor_wrench_trace.py'),exp/'protocol.md',exp/'run.sh',
              route.ROOT/old['protocol'],route.ROOT/old['collection'],route.ROOT/old['result']]:
        cfg['references'][route.rel(f)]=route.sha(f)
    cap=100+len(ROLES)*(source.END-100)
    assert cap==1100
    cfg.update(stage=STAGE,record='records/evaluations/'+STAGE,maximum_unique_controls=cap,
        maximum_physics_substeps=cap*5,maximum_control_transitions=896*cap,
        wrench=dict(worlds=IDS,first=FIRST,exclusive_end=LAST,interval_ms=4,source=old['collection_sha256']))
    cfg['standing_pair']['roles']=list(ROLES)
    cfg['entry_capture'].update(roles=ROLES,study='two frozen knee-phase candidates with per-solve ground observations')
    cfg['environment']['run_id']=STAGE
    cfg['solver_comparison']['maximum_solver_launches']=500+len(ROLES)*route.matched.solve_count(source.END)
    route.write(PLAN,cfg)
    node.update(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN))
    task.update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True,current_protocol_execution='sample-ready')
    project.update(current_phase=STAGE,current_protocol_execution=STAGE+'-sampling')
    project['goal_execution'].update(current_protocol=route.rel(PLAN),current_protocol_execution='sample-ready')
    route.write(route.PROJECT,project)
    with patch.object(source.current.support,'solve_packet',source.paired_plan),patch.object(source.current,'Rise',source.NeckRelease),patch.object(source,'ROLES',ROLES),patch.multiple(
         source.base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=source.LABELS,collect=collect):
        source.base.main()
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
