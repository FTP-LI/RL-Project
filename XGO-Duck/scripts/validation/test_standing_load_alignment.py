"""One factor only: which solved foot loads go to the rising controller."""
from pathlib import Path
from unittest.mock import patch
import copy,fcntl
import torch,warp as wp,numpy as np
import test_standing_transfer_repeatability as base
from getup_support_credit_device import SolvedFloorLoad

dev=base.route
KEY='standing_load_alignment'
STAGE=KEY.replace('_','-')
PLAN=dev.ROOT/'configs/experiments'/(KEY+'.json')
REPORT=dev.ROOT/'records/reports'/STAGE
ROLES=(*base.s.ROLES,'aligned')
LABELS={**dev.reference.LABELS,ROLES[-1]:'取接触刷新前双脚载荷'}
Parent=base.NeckRelease
native_put=base.s.put
native_collect=base.collect

def collect(env,cfg,actors,folder,observer,watch,ledger):
    device=env.device
    labels=iter(ROLES)
    logs={name:[] for name in ROLES}
    meter=SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
    refresh=env.sim.forward
    key=None;clock=-1;cached=None
    class Phase(dev.release.recorder.Composition):
        def action(self,k,sensed,previous):
            nonlocal clock,key
            if k==100:key=next(labels)
            clock=k
            return super().action(k,sensed,previous)
    def capture(*a,**kw):
        nonlocal cached
        if 330<=clock<549:
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device)),sync_enter=True,sync_exit=True):
                meter.capture()
            cached=(clock+1,(wp.to_torch(meter.normal)[:,2:4]/meter.weight).cpu().numpy(),
                    env.sim.data.sensordata[:,[19,23]].cpu().numpy()>0)
        return refresh(*a,**kw)
    for i,side in zip([19,23],['left','right']):
        assert int(env.sim.mj_model.sensor('feet_ground_contact_'+side+'_foot_collision_found').adr[0])==i
    class Aligned(Parent):
        def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
            k=elapsed+175
            assert k==clock
            if k==330:return super().step(elapsed,qpos,qvel,sensed,previous,feet,head)
            tick,normal,contact=cached
            assert tick==k
            before=normal[self.world]
            chosen=before if key==ROLES[-1] else feet
            # The shadow calculation uses private copies of all writable planner histories.
            # The original policy is stateless; the scratch forward kinematics are recomputed on each call.
            twin=copy.copy(self)
            twin.events=[];twin.gap=copy.deepcopy(self.gap)
            twin.replay=copy.copy(self.replay)
            twin.replay.integral=self.replay.integral.copy()
            twin.replay.history=self.replay.history.copy()
            twin.replay.law=copy.copy(self.replay.law)
            twin.replay.law.reference=copy.deepcopy(self.replay.law.reference)
            other=feet if key==ROLES[-1] else before
            alternative=Parent.step(twin,elapsed,qpos,qvel,sensed,previous,other,head)
            # Only this call updates live histories and sends a command.
            sent=super().step(elapsed,qpos,qvel,sensed,previous,chosen,head)
            logs[key].append((k,self.world,before,feet,chosen,contact[self.world],head,sent.copy(),alternative.copy(),
                              self.replay.entry or -1,twin.replay.entry or -1))
            return sent
    def put(ctl,payload):
        native_put(ctl,payload)
        for world,obj in ctl.rises.items():
            obj.__class__=Aligned
            obj.world=world
    with patch.object(dev.release.recorder,'Composition',Phase),patch.object(env.sim,'forward',capture),patch.object(base.s,'put',put),patch.object(base,'NeckRelease',Aligned):
        native_collect(env,cfg,actors,folder,observer,watch,ledger)
    meter.check()
    for role,packets in logs.items():
        dest=folder/role/'clock.npz'
        data={n:np.stack(z) for n,z in zip(['k','world','before','after','input','contact','head','sent','other','entry','other_entry'],zip(*packets),strict=True)}
        np.savez_compressed(dest,**data)
        ledger['branches'][role]['clock_sha256']=dev.sha(dest)
        print('LOAD_CLOCK',role,len(packets),'different targets',int((abs(data["sent"]-data["other"]).max(1)>1e-5).sum()),flush=True)

def main():
    if not PLAN.exists():
        p=dev.read(dev.PROJECT);g=p['goal_execution']
        assert not p['staged_training_request']['simulation_running']
        cfg=dev.read(base.PLAN,g[base.KEY]['protocol_sha256'])
        evidence=g['standing_support_clock']
        data=dev.read(dev.ROOT/evidence['collection'],evidence['collection_sha256'])
        assert data['status']=='collected' and not data['learning_updates']
        assert cfg["environment"]["seed"]==1257 and cfg['composition']['foot_friction']==.8
        cfg.update(stage=STAGE,record="records/evaluations/"+STAGE)
        cfg['environment']['run_id']=STAGE
        cfg['entry_capture'].update(roles=ROLES,study='Delayed neck in all arms. Change only foot load time for planned rises during k331..549.')
        cfg['standing_pair']['roles']=list(ROLES)
        for k,f in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            cfg[k][f]=dict.fromkeys(ROLES,cfg[k][f][ROLES[0]])
        for path in [Path(__file__).resolve(),dev.ROOT/evidence['collection'],dev.ROOT/'records/experiments'/STAGE/'protocol.md']:
            cfg['references'][dev.rel(path)]=dev.sha(path)
        dev.write(PLAN,cfg)
        g[KEY]=dict(status='sample-ready',run_id=STAGE,protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN))
        p['staged_training_request'].update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True)
        dev.write(dev.PROJECT,p)
    with patch.multiple(base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        base.main()

if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
