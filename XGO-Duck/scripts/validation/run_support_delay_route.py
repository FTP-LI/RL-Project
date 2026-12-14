"""Change only the minimum handoff wait. Preserve the accepted actors and the entire nominal route."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import run_rise_support_delay as delay
import run_rise_entry_wait as shared
import torch
import run_online_standing_transfer as origin
import score_walk_stance_nominal as nominal

dev=origin.dev
ROOT=dev.ROOT
KEY='support_delay_route'
STAGE=KEY.replace('_','-')
PLAN=ROOT/'configs/experiments'/(KEY+'.json')
REPORT=ROOT/'records/reports'/STAGE
EXP=ROOT/'records/experiments'/STAGE

def freeze():
    project=dev.read(dev.PROJECT)
    g=project['goal_execution'];s=project['staged_training_request']
    assert not s['simulation_running'] and not s['learning_running'] and not s['deployment_authorized_now']
    assert g[KEY]['status']=='planned'
    old=g['accepted_route_nominal']
    cfg=dev.read(ROOT/old['protocol'],old['protocol_sha256'])
    assert cfg['composition']['foot_friction']==1. and cfg['live_getup']['controller']=='neck-release'
    assert cfg['environment']['seed']==1257 and cfg['composition']['maximum_controls']==2125
    assert len(cfg['models'])==10 and len({z['model_sha256'] for z in cfg['models'].values()})==9 and cfg['composition']['worlds']==896
    assert cfg['seven_command']['minimum_overall']==852 and set(cfg['seven_command']['minimum_by_command'].values())=={122}
    screen=g['rise_support_delay']
    assert screen['pass_screen'] and dev.read(ROOT/screen['result'],screen['result_sha256'])['gains']==[439,677]
    assert dev.sha(EXP/'protocol.md')==g[KEY]['protocol_sha256']
    cfg.update(stage=STAGE,record="records/evaluations/"+STAGE)
    cfg['environment']['run_id']=STAGE
    cfg['support_delay']=dev.read(ROOT/screen['protocol'],screen['protocol_sha256'])['support_delay']
    for path in [Path(__file__).resolve(),ROOT/old['protocol'],ROOT/screen['result'],EXP/'protocol.md',EXP/'run.sh',Path(delay.__file__),Path(shared.__file__)]:
        cfg['references'][dev.rel(path)]=dev.sha(path)
    dev.write(PLAN,cfg)
    g[KEY].update(status='sample-ready',protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN),development_seed=1257,independent_seed_reserved=2247)
    g.update(current_phase=STAGE,current_protocol=dev.rel(PLAN),current_protocol_execution='sample-ready')
    s.update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True,current_protocol_execution='sample-ready')
    project.update(current_phase=STAGE)
    dev.write(dev.PROJECT,project)
    print('FROZEN',dev.sha(PLAN),flush=True)

class Recorder(origin.origin.Record):
    def save(self):
        super().save()
        dev.write(self.folder/'delay.json',{str(w):dict(event=r.event,trace=r.trace,delay=getattr(r.replay,'delay',None)) for w,r in self.rises.items()})

def collect(env,plan,actors,folder,observer,watch,ledger):
    # The original controller runs in shadow until its first eligible handoff.
    with patch.object(shared,'WaitReplay',delay.WaitReplay),patch.multiple(origin.origin,Rise=shared.GuardedRise,Record=Recorder):
        origin.origin.collect(env,plan,actors,folder,observer,watch,ledger)
    for role,branch in ledger['branches'].items():
        branch['support_delay_sha256']=dev.sha(folder/role/'pivot-journal/delay.json')

def score():
    with patch.object(dev.matched,'score',nominal.score):dev.cross.score()
    project=dev.read(dev.PROJECT)
    node=project['goal_execution'][KEY]
    recorded=dev.read(ROOT/node['result'],node['result_sha256'])
    assert recorded['friction']==1. and recorded['seed']==1257
    check={}
    for name,row in recorded['results'].items():
        poses=[x for b in ('requested','actual') for x in row['getup'][b].values()]
        check[name]=bool(len(poses)==8 and all(x['timely_holds']>=.95*x['episodes'] for x in poses)
                  and row['controls']==2125 and row['roll_complete']>=812 and row['passed_development_gate']
                  and row['complete']>=852 and len(row['commands'])==7 and all(x['complete']>=122 for x in row['commands'].values()))
    dec=REPORT/'decision.json'
    dev.write(dec,dict(roles=check,passed=len(check)==2 and all(check.values()),friction=1.,source=node['result_sha256'],hardware_io=False,learning_updates=0))
    node.update(decision=dev.rel(dec),decision_sha256=dev.sha(dec),both_repeats_passed=dev.read(dec)['passed'])
    dev.write(dev.PROJECT,project)
    print('SUPPORT_DELAY_ROUTE',check,flush=True)

if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not PLAN.exists():freeze()
        spec=dev.read(PLAN)
        assert spec['composition']['foot_friction']==1. and spec['models']==dev.read(origin.PLAN)['models']
        driver=origin.origin.online.previous.live.neck
        with patch.multiple(driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,collect=collect),patch.object(dev.reference,'score',score):
            driver.main()
