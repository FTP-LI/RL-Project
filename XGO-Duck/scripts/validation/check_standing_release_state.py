"""Save and reload the full release state in fresh processes. Qualification only, no policy score."""
import copy,fcntl,sys
from pathlib import Path
from unittest.mock import patch
import torch,numpy as np
import run_walk_stance_route as route
from getup_disk_fork import save_fork,load_fork
from getup_release_fork_state import signature,digest

dev=route.dev
base='standing-release-state'
OUT=dev.ROOT/'records/reports'/base
BIN=dev.ROOT/'records/evaluations'/base/'release.pt.gz'
roles=tuple(dev.ROLES)
END=110

def collect(env,plan,actors,folder,observer,watch,ledger):
    mode=plan['release_check']['mode']
    original=dev.release.recorder.StandingFork
    class Disk(original):
        def __init__(self,plant,ctl,actor,amount):
            super().__init__(plant,ctl,actor,amount)
            assert plant.common_step_counter==100
            state=dict(physical=self.plant.verify(),controller_sha256=self.expected)
            if mode=='save':
                assert not BIN.exists()
                digest_file=save_fork(self,BIN)
            else:
                first=dev.read(OUT/'save.json',plan['release_check']['receipt_sha256'])
                digest_file=first['archive_sha256']
                # Load before the collector assigns a branch or a solver clock.
                # Restore through the unwrapped base so the first role is not consumed twice.
                self.restore=super().restore
                try:
                    plant.sim.data.qpos[0,0].add_(.03125)
                    ctl.commands.history[0,0,0].add_(.125)
                    proof=load_fork(self,BIN,digest_file)
                finally:del self.restore
                assert proof==first['proof']
                assert proof['physical']['counters']==[100,500]
            actual=dict(physical=self.plant.verify(),controller_sha256=self.expected)
            ledger['release_state']=dict(mode=mode,bootstrap=state,archive_sha256=digest_file,proof=actual,
                bytes=BIN.stat().st_size,archive=dev.rel(BIN))
            print("RELEASE_STORE",mode,actual,flush=True)
    # Retain the task's real timeout and stop this diagnostic at 10 controls after release.
    short=copy.deepcopy(plan)
    short['composition']['maximum_controls']=END
    with patch.object(dev.release.recorder,'StandingFork',Disk):
        dev.cross.collect(env,short,actors,folder,observer,watch,ledger)
    item=ledger["release_state"]
    order=[]; readback={}
    for role in roles:
        arm=ledger['branches'][role]
        assert arm['controls']==END and dev.read(folder/role/'restored-fork.json')==item['proof']
        with np.load(folder/role/'first-target-0100.npz') as z:
            readback[role]={name:digest(signature(z[name])) for name in ('observed','previous_target','actual_target')}
            order.append(z['actual_target'])
    assert readback[roles[0]]==readback[roles[1]] and np.array_equal(*order)
    item['release_inputs']=readback[roles[0]]
    if mode=='restore':
        first=dev.read(OUT/'save.json',plan['release_check']['receipt_sha256'])
        assert item['release_inputs']==first['release_inputs']
        assert ledger['release_routing_sha256']==first['routing']
    item.update(routing=ledger['release_routing_sha256'],prefix=ledger['prefix']['chunks'][0]['sha256'],
        holdout=False,learning_updates=0,hardware_io=False,steps_per_branch=END-100)
    dev.write(OUT/(mode+'.json'),item)
    print("PASS",mode,"two restores, identical release observations, histories and targets",flush=True)

def main(mode):
    assert mode in ('save','restore')
    stage=base+'-'+('readback' if mode=='restore' else mode);key=stage.replace('-','_')
    plan=dev.ROOT/'configs/experiments'/(key+'.json')
    p=dev.read(dev.PROJECT);g=p['goal_execution'];task=p['staged_training_request']
    assert not task['simulation_running'] and not task['learning_running'] and not task['deployment_authorized_now']
    if not plan.exists():
        cfg=dev.read(route.PLAN,g[route.KEY]['protocol_sha256'])
        assert cfg['environment']['seed']==1257 and cfg['composition']['foot_friction']==.8
        cfg.update(stage=stage,record='records/evaluations/'+stage,release_check=dict(mode=mode,end=END))
        if mode=='restore':
            assert g['standing_release_state_save']['status']=='reviewed'
            cfg['release_check']['receipt_sha256']=g['standing_release_state_save']['proof_sha256']
        cfg['environment']['run_id']=stage
        cap=100+len(roles)*(END-100)
        cfg.update(maximum_unique_controls=cap,maximum_physics_substeps=cap*5,maximum_control_transitions=896*cap)
        cfg['solver_comparison']['maximum_solver_launches']=500+len(roles)*dev.matched.solve_count(END)
        for path in [Path(__file__).resolve(),Path(__file__).with_name('getup_disk_fork.py'),dev.ROOT/'records/experiments'/base/'protocol.md']:
            cfg['references'][dev.rel(path)]=dev.sha(path)
        dev.write(plan,cfg)
        g[key]=dict(status='sample-ready',run_id=stage,protocol=dev.rel(plan),protocol_sha256=dev.sha(plan))
        task.update(current_stage=stage,current_protocol=dev.rel(plan),current_protocol_frozen=True)
        dev.write(dev.PROJECT,p)
    cfg=dev.read(plan)
    with (patch.multiple(dev.driver,KEY=key,STAGE=stage,PLAN=plan,REPORT=OUT/('observer-'+mode+'-verified'),ROLES=roles,collect=collect),
          patch.multiple(dev.parent,config=dev.release.base.configured,PLAN=plan,RecordedObserver=dev.matched.forward.RetryObserver),
          patch.multiple(dev.matched,KEY=key,STAGE=stage,ROLES=roles,PLAN=plan,REPORT=OUT,REFERENCES=roles,CANDIDATES=(),
            MODEL_SLOTS=cfg['getup_weight_comparison']['model_by_role'],LABELS=dev.reference.LABELS),
          patch.multiple(dev.cross,ROLES=roles,ROLL_BY_ROLE=cfg['cross_comparison']['roll_by_role']),
          patch.object(dev.release.comparison.feedback,'components',dev.driver.isolated_components)):
        dev.driver.sample()
    p=dev.read(dev.PROJECT)
    node=p['goal_execution'][key]
    ledger=dev.read(dev.ROOT/node['collection'],node["collection_sha256"])
    proof=OUT/(mode+'.json')
    assert ledger['status']=='collected' and ledger['release_state']==dev.read(proof)
    assert ledger['controls']==120 and ledger['physics_substeps']==600 and ledger['actor_weights_unchanged']
    node.update(status='reviewed',proof=dev.rel(proof),proof_sha256=dev.sha(proof),hardware_io=False,learning_updates=0)
    dev.write(dev.PROJECT,p)
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(sys.argv[1])
