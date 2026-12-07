"""Change only the terminal tilt residual; restore the independently verified development entry."""
import fcntl
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import test_getup_terminal_height_reserve as height
from getup_disk_fork import load_fork
from screen_getup_terminal_tilt import limit_trunk_angle

route=height.route
physical=height.physical
KEY='getup_terminal_tilt'
STAGE=KEY.replace('_','-')
PLAN=route.ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=route.ROOT/'records/reports'/STAGE
ROLES=(height.ROLES[0],'original-tilt-first','original-tilt-repeat','eight-degree-terminal-tilt')
LABELS=dict(route.reference.LABELS,**dict(zip(ROLES[1:],('原终点倾角第一遍','原终点倾角第二遍','终点倾角上限8度'))))

def collect(env,cfg,actors,folder,observer,watch,ledger):
    original=physical.retime
    source=route.read(route.ROOT/'records/experiments/getup-disk-fork/control-175-capture.json')
    context={}
    class DiskEntry(physical.base.StandingFork):
        def __init__(self,*args):
            super().__init__(*args)
            proof=load_fork(self,Path.home()/'XGO-Duck/getup-disk-fork/control-175.pt.gz',source['sha256'])
            assert proof==source['proof']
    class Context(route.PlantedShift):
        def __call__(self,*args):
            context['controller']=self
            return super().__call__(*args)
    def extend_tilt(path):
        ctl=context['controller'];role=ctl.folder.parent.name
        guard=height.SelfContact(ctl.model,ctl.data,path[0])
        with height.keep_support(physical.height_solver,ctl.model,ctl.data,guard),limit_trunk_angle(ctl.model,ctl.data,8.) if role==ROLES[-1] else nullcontext():
            tail=physical.extend(ctl.model,ctl.data,path[-1],path[-1,2]-.003)
        return original(np.concatenate([path,tail]))
    with (patch.object(physical.base,'StandingFork',DiskEntry),patch.object(route,'PlantedShift',Context),
          patch.object(physical,'retime',extend_tilt),patch.object(height,'ROLES',ROLES),
          patch.object(physical.SelfContact,'apply',lambda self,module:nullcontext())):
        height.collect(env,cfg,actors,folder,observer,watch,ledger)
    ledger['disk_entry_source']=cfg['disk_entry_source']
    assert all(p==source['proof'] for p in ledger['support_fork'].values())

def main():
    if not PLAN.exists():
        project=route.read(route.PROJECT)
        prev=project['goal_execution']['getup_planted_ankle_feedback']
        assert prev['status']=='reviewed' and not project['staged_training_request']['simulation_running']
        cfg=route.read(height.PLAN)
        for a,b in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            slots=cfg[a][b];slots.update(dict.fromkeys(ROLES,slots[ROLES[0]]))
        cfg.update(stage=STAGE,record='records/evaluations/'+STAGE);cfg['environment']['run_id']=STAGE
        cfg['standing_pair']['roles']=list(ROLES)
        cfg['support_path'].update(only_change='additional terminal tilt limit 8 degrees, unchanged height',prior_controller_repeats=list(ROLES[1:3]))
        source=project['goal_execution']['getup_disk_entry_native_save']
        cfg['disk_entry_source']=dict(collection=source['collection'],sha256=source['collection_sha256'],shared_until_state=175,
            posture_labels='from the archived entry source',fork_control=175)
        for p in (Path(__file__).resolve(),Path(__file__).with_name('screen_getup_terminal_tilt.py'),REPORT/'planned-poses.csv',
                  route.ROOT/'records/experiments/getup-disk-fork/control-175-capture.json'):
            cfg['references'][route.rel(p)]=route.sha(p)
        route.write(PLAN,cfg)
        project['goal_execution'][KEY]=dict(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,project)
    with patch.multiple(physical.base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        physical.base.main()
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
