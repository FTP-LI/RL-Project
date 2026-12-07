"""Collect solved ground wrenches at standing handoff on the existing four-branch replay."""
from pathlib import Path
from unittest.mock import patch
import fcntl
import numpy as np
import torch
import warp as wp
import test_getup_blend_one_packet as source
from getup_floor_wrench_trace import capture

route=source.route
KEY="getup_standing_yaw_wrench"
STAGE=KEY.replace("_","-")
PLAN=route.ROOT/"configs/experiments"/(KEY+".json")
REPORT=route.ROOT/"records/reports"/STAGE
IDS=[176,223,677,404,428]
FIRST,LAST=365,421


def collect(env,cfg,actors,folder,observer,watch,ledger):
    meter=route.SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
    device=meter.device
    lookup=np.full(env.num_envs,-1,dtype=np.int32);lookup[IDS]=np.arange(len(IDS))
    selected=wp.array(lookup,dtype=int,device=device)
    trunk=env.sim.mj_model.body("robot/trunk_base").id
    counts=wp.zeros(len(IDS),dtype=int,device=device)
    fields=wp.zeros((len(IDS),64,10),dtype=float,device=device)
    logs={}
    class Measures(route.release.ReleaseClock):
        def __init__(self,*args):
            super().__init__(*args)
            solve=self.solve
            def measured():
                k=env.common_step_counter
                take=FIRST<=k<LAST and self.role in source.ROLES[1:]
                if take:
                    before=env.sim.data.time[IDS].clone()
                solve()
                if not take:return
                d=env.sim.wp_data;c=d.contact
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                    counts.zero_();fields.zero_();meter.capture()
                    wp.launch(capture,dim=meter.capacity,inputs=[env.sim.wp_model.opt.cone,meter.floor,d.nacon,c.geom,c.worldid,meter.kinds,selected,c.frame,c.pos,c.friction,c.dim,c.efc_address,d.efc.force,d.njmax,counts,fields],device=device)
                def host(t):return t.detach().cpu().numpy().copy()
                logs.setdefault(self.role,[]).append((k,host(env.sim.data.time[IDS]-before),host(wp.to_torch(counts)),host(wp.to_torch(fields)),
                    host(wp.to_torch(meter.normal)[IDS]),host(wp.to_torch(d.subtree_com)[IDS,trunk]),host(env.sim.data.qpos[IDS]),host(env.sim.data.qvel[IDS])))
            self.solve=measured
    with patch.object(route.release,"ReleaseClock",Measures):
        source.collect(env,cfg,actors,folder,observer,watch,ledger)
    assert set(logs)==set(source.ROLES[1:])
    for role,records in logs.items():
        control,dt,count,contact,normal,com,qpos,qvel=map(np.asarray,zip(*records))
        assert count.max()<=64 and np.isfinite(contact).all() and (dt>0).all()
        for k in range(FIRST,LAST):np.testing.assert_allclose(dt[control==k].sum(axis=0),.02,atol=8e-6)
        np.testing.assert_allclose(contact[:,:,:,6].sum(axis=2),normal[:,:,0],rtol=2e-4,atol=2e-4)
        f=folder/role/"standing-wrench.npz"
        np.savez_compressed(f,worlds=IDS,control=control,dt=dt,count=count,contacts=contact,normal=normal,com=com,qpos=qpos,qvel=qvel)
        ledger["branches"][role]["standing_wrench_sha256"]=route.sha(f)


def main():
    if not PLAN.exists():
        p=route.read(route.PROJECT);n=p["goal_execution"][source.KEY]
        cfg=route.read(route.ROOT/n["protocol"],n["protocol_sha256"])
        cfg.update(stage=STAGE,record="records/evaluations/"+STAGE)
        cfg["environment"]["run_id"]=STAGE
        cfg["standing_wrench"]=dict(worlds=IDS,first=FIRST,stop=LAST,source=n["collection_sha256"])
        for f in (Path(__file__).resolve(),Path(__file__).with_name("getup_floor_wrench_trace.py")):
            cfg["references"][route.rel(f)]=route.sha(f)
        REPORT.mkdir(exist_ok=True,parents=True);route.write(PLAN,cfg)
        p["goal_execution"][KEY]=dict(status="sample-ready",protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        p["staged_training_request"].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,p)
    with patch.multiple(source.base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=source.ROLES,LABELS=source.LABELS,collect=collect):
        source.base.main()


if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX);main()
