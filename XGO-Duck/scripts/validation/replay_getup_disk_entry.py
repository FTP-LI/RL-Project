"""Record and replay a physical control-175 get-up entry in independent CUDA processes."""
import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from getup_disk_fork import save_fork,load_fork
import test_getup_planted_ankle_feedback as prior

route,base=prior.route,prior.physical.base
ROOT=route.ROOT
ROLES=(prior.ROLES[0],)
END=201
OUT=ROOT/'records/experiments/getup-disk-fork'

def run(mode):
    stage='getup-disk-entry-native-'+mode;key=stage.replace('-','_')
    plan=ROOT/'configs/experiments'/f'{key}.json';report=ROOT/'records/reports'/stage
    project=route.read(route.PROJECT)
    if not plan.exists():
        prev=project['goal_execution'][prior.KEY]
        assert prev['status']=='reviewed' and not project['staged_training_request']['simulation_running']
        cfg=route.read(prior.PLAN,prev['protocol_sha256'])
        cfg['composition']['maximum_controls']=END;cfg['environment']['run_id']=stage
        cfg['standing_pair']['roles']=list(ROLES)
        cfg.update(stage=stage,record='records/evaluations/'+stage,maximum_unique_controls=END,maximum_physics_substeps=5*END,maximum_control_transitions=896*END)
        cfg['solver_comparison']['maximum_solver_launches']=500+route.matched.solve_count(END)
        cfg['entry_replay']=dict(mode=mode,control=175,compare_until=200,original_controller=True)
        for f in (Path(__file__).resolve(),Path(__file__).with_name('getup_disk_fork.py'),OUT/'restored.json'):
            cfg['references'][route.rel(f)]=route.sha(f)
        report.mkdir(exist_ok=True);route.write(plan,cfg)
        project['goal_execution'][key]=dict(status='sample-ready',protocol=route.rel(plan),protocol_sha256=route.sha(plan),run_id=stage)
        project['staged_training_request'].update(current_stage=stage,current_protocol=route.rel(plan),current_protocol_frozen=True)
        route.write(route.PROJECT,project)
    def collect(env,cfg,actors,folder,observer,watch,ledger):
        original=route.release.recorder.Composition
        result={}
        class AtEntry(original):
            def action(self,k,sensed,previous):
                if k==175:
                    info=prior.physical.gpu_sample()
                    cap=int((info['total_mib']*cfg['composition']['observer']['gpu_memory_fraction_limit']-info['used_mib'])*1024**2)
                    fork=base.StandingFork(env,self,actors['getup'],cap)
                    local=Path.home()/'XGO-Duck/getup-disk-fork/control-175.pt.gz'
                    result['before_load']=fork.restore()
                    if mode=='save':
                        digest=save_fork(fork,local)
                        proof=load_fork(fork,local,digest)
                        route.write(OUT/'control-175-capture.json',dict(sha256=digest,proof=proof,bytes=local.stat().st_size,
                            protocol=route.rel(plan),protocol_sha256=route.sha(plan)))
                    else:
                        saved=route.read(OUT/'control-175-capture.json')
                        proof=load_fork(fork,local,saved['sha256'])
                        assert proof==saved['proof']
                    sensed.copy_(env.obs_buf['actor']);previous.copy_(env.action_manager.get_term('joint_pos').previous_target)
                    assert proof['physical']['counters']==[175,875]
                    result['loaded']=proof
                    route.write(OUT/f'control-175-{mode}.json',result)
                return super().action(k,sensed,previous)
        with patch.object(route.release.recorder,'Composition',AtEntry),patch.object(route,'ROLES',ROLES):
            route.collect(env,cfg,actors,folder,observer,watch,ledger)
        ledger['disk_entry']=result
    with patch.multiple(base,KEY=key,STAGE=stage,PLAN=plan,REPORT=report,ROLES=ROLES,LABELS=prior.LABELS,collect=collect):
        base.main()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['save','restore']);mode=p.parse_args().mode
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(mode)
