"""Compare a contact-conditioned head clearance against two self-contact-aware paths."""
import fcntl
import json
from pathlib import Path
from unittest.mock import patch
import torch
from scipy.optimize import least_squares
import test_getup_self_contact_physical as prior
from plan_getup_collision_aware import SelfContact
from screen_getup_head_release_balance import keep_support

route=prior.route
KEY='getup_head_release_balance_physical'
STAGE=KEY.replace('_','-')
REPORT=route.ROOT/'records/reports'/STAGE
PLAN=route.ROOT/'configs/experiments'/f'{KEY}.json'
ROLES=(prior.ROLES[0],'aware-path-first','aware-path-repeat','support-before-lift')
LABELS=dict(route.reference.LABELS,**dict(zip(ROLES[1:],('碰撞约束第一遍','碰撞约束第二遍','支撑后抬头'))))
collect_prior=prior.collect


class SupportBeforeLift(SelfContact):
    def apply(self,module):
        return keep_support(module,self.model,self.data,self)


def collect(env,cfg,actors,folder,observer,watch,ledger):
    guards={}
    original_waypoints=prior.solve_path
    original_extension=prior.extend
    def waypoints(model,data,start,end,**kw):
        if prior.waypoint_solver.least_squares is not least_squares:
            # The candidate has already installed both residuals.
            return original_waypoints(model,data,start,end,**kw)
        guard=SelfContact(model,data,start)
        guards[id(data)]=guard
        with guard.apply(prior.waypoint_solver):return original_waypoints(model,data,start,end,**kw)
    def extension(model,data,q,lower):
        if prior.height_solver.least_squares is not least_squares:return original_extension(model,data,q,lower)
        with guards[id(data)].apply(prior.height_solver):return original_extension(model,data,q,lower)
    with (patch.object(prior,'solve_path',waypoints),patch.object(prior,'extend',extension),
          patch.object(prior,'SelfContact',SupportBeforeLift),patch.object(prior,'ROLES',ROLES)):
        collect_prior(env,cfg,actors,folder,observer,watch,ledger)


def main():
    previous=route.read(prior.REPORT/'decision.json')
    assert not previous['continue_training'] and not previous['reserved_seed_used']
    if not PLAN.exists():
        project=route.read(route.PROJECT);n=project['goal_execution'][prior.KEY]
        assert n['status']=='reviewed' and not project['staged_training_request']['simulation_running']
        cfg=route.read(prior.PLAN,n['protocol_sha256'])
        for a,b in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            slots=cfg[a][b];slots.update(dict.fromkeys(ROLES,slots[ROLES[0]]))
        cfg.update(stage=STAGE,record='records/evaluations/'+STAGE)
        cfg['environment']['run_id']=STAGE;cfg['standing_pair']['roles']=list(ROLES)
        cfg['support_path'].update(prior_controller_repeats=list(ROLES[1:3]),only_change='keep head near the ground while COM is outside the two-foot polygon')
        for file in (Path(__file__),Path(__file__).with_name('screen_getup_head_release_balance.py'),
                     Path(__file__).with_name('check_getup_stance_torque.py'),prior.REPORT/'decision.json',
                     route.ROOT/'records/reports/getup-head-release-balance/waypoints.csv'):
            cfg['references'][route.rel(file)]=route.sha(file)
        REPORT.mkdir(exist_ok=True);route.write(PLAN,cfg)
        project['goal_execution'][KEY]=dict(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,project)
    with patch.multiple(prior.base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        prior.base.main()


if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
