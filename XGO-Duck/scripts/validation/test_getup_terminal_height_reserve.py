"""Run two zero-reserve endings and one 8 mm ending from the same physical standing fork."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from scipy.optimize import least_squares
import test_getup_head_release_balance as source
import test_getup_self_contact_physical as physical
from check_getup_waypoint_segments import inspect
from plan_getup_collision_aware import SelfContact
from screen_getup_head_release_balance import keep_support

route=source.route
KEY='getup_terminal_height_reserve'
STAGE=KEY.replace('_','-')
PLAN=route.ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=route.ROOT/'records/reports'/STAGE
ROLES=(source.ROLES[0],'zero-height-first','zero-height-repeat','eight-mm-terminal-height')
LABELS=dict(route.reference.LABELS,**dict(zip(ROLES[1:],('原终点高度第一遍','原终点高度第二遍','终点抬高8毫米'))))

def collect(env,cfg,actors,folder,observer,watch,ledger):
    original=physical.solve_path
    common_paths={}
    lower=cfg['environment']['criteria']['nominal_height_m']-cfg['environment']['criteria']['height_tolerance_m']
    def plan(model,data,start,end,**kw):
        raised=physical.waypoint_solver.least_squares is not least_squares
        guard=SelfContact(model,data,start)
        key=(start.tobytes(),end.tobytes())
        if key not in common_paths:
            with keep_support(physical.waypoint_solver,model,data,guard):
                _,path=original(model,data,start,end,**kw)
            last=inspect(model,data,path[-1])
            if last['height_mm']<lower*1000 or (last['margin_mm'] or 0)<5:
                with keep_support(physical.height_solver,model,data,guard):
                    extra=physical.extend(model,data,path[-1],lower)
                path=np.concatenate([path,extra])
            common_paths[key]=path.copy()
        path=common_paths[key]
        # Both groups execute the same transition, then exactly twelve more terminal waypoints.
        # The solver's lower argument carries a built-in 3 mm clearance, so remove it first.
        goal=path[-1,2]-.003+(.008 if raised else 0.)
        with keep_support(physical.height_solver,model,data,guard):
            tail=physical.extend(model,data,path[-1],goal)
        return [],np.concatenate([path,tail])
    with patch.object(physical,'solve_path',plan),patch.object(physical,'ROLES',ROLES):
        physical.collect(env,cfg,actors,folder,observer,watch,ledger)

def main():
    if not PLAN.exists():
        project=route.read(route.PROJECT);node=project['goal_execution'][source.KEY]
        assert node['status']=='reviewed' and not project['staged_training_request']['simulation_running']
        result=route.read(route.ROOT/node['result'],node['result_sha256'])
        assert not result['continue_training']
        cfg=route.read(source.PLAN,node['protocol_sha256'])
        for a,b in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            slots=cfg[a][b];slots.update(dict.fromkeys(ROLES,slots[ROLES[0]]))
        cfg.update(stage=STAGE,record='records/evaluations/'+STAGE);cfg['environment']['run_id']=STAGE
        cfg['standing_pair']['roles']=list(ROLES)
        cfg['support_path'].update(prior_controller_repeats=list(ROLES[1:3]),only_change='terminal vertical target +8 mm',terminal_waypoints=12)
        for path in (Path(__file__).resolve(),route.ROOT/node['result'],route.ROOT/'records/reports/getup-terminal-height-reserve/planned-extension.csv'):
            cfg['references'][route.rel(path)]=route.sha(path)
        REPORT.mkdir(exist_ok=True);route.write(PLAN,cfg)
        project['goal_execution'][KEY]=dict(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,project)
    with patch.multiple(physical.base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        physical.base.main()

if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
