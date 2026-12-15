"""Query left sole geometry at archived solve inputs. No integration, no motor command dispatch."""
from pathlib import Path
import fcntl,hashlib,json,gzip
import numpy as np,torch,warp as wp
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork
from getup_support_credit_device import SolvedFloorLoad

root=Path(__file__).resolve().parents[2]
out=root/'records/evaluations/rise-head-onset-677'
exp=root/'records/experiments'/out.name
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def watch(message):
    print(message,flush=True)
    (exp/'monitor.md').write_text('# 交接前左脚位置分项复查\n\n[试验条件](protocol.md) · [日志](height.log)\n\n'+message+'\n')
def main():
    proj=read(root/'project.json');s=proj['staged_training_request']
    assert s['current_stage']==out.name and s['simulation_running'] and not s['learning_running'] and not s['deployment_authorized_now']
    g=proj['goal_execution']['rise_head_onset_677']
    file=root/g['height'];assert sha(file)==g['height_sha256']
    cfg=read(file)
    for key,h in cfg['sources'].items():assert sha(root/key)==h,key
    plan=read(root/cfg['source_plan'])
    assert plan['environment']['seed']==1257 and plan['composition']['foot_friction']==1.
    src=root/'records/reports/rise-load-timing'
    meta=read(src/'receipt.json')
    proof=read(root/plan['record']/'handoff.json')
    here=root/'records/reports'/out.name
    with np.load(here/'ankle-a.npz') as x,np.load(here/'ankle-b.npz') as y:
        pairs=[('677',677,6,x['trace'][6].copy(),y['trace'][6].copy())]
    with np.load(here.parent/'rise-knee-brake-probe/439.npz') as z:
        for label,i,j in [('439a',0,1),('439b',3,2)]:
            pairs.append((label,439,15,z['sub'][i,15].copy(),z['sub'][j,15].copy()))
    groups=[(0,1),(1,2),(2,3),(3,21)]
    dest=out/'height.json.gz';assert not dest.exists()
    results=[]
    with base.setup(plan) as (env,actors):
        ctl=base.cmp.Composition(plan,actors,env.device)
        fork=base.make_fork(env,ctl,actors,plan)
        got=load_fork(fork,Path.home()/'XGO-Duck/rise-nominal-reserve/physical.pt.gz',proof['sha256'])
        assert got==proof['proof'] and env.num_envs==896 and env.cfg.decimation==5
        assert np.all(base.cpu(env.sim.model.geom_friction)[:,[12,30],0]==1.)
        meter=SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
        data=env.sim.wp_data
        def cpu(field):return wp.to_torch(field)
        def grab(field,ids):return cpu(field)[ids].cpu().numpy().copy()
        assert meter.floor==0 and env.sim.mj_model.geom_pos[0,2]==0
        geom=meter.kinds.numpy();cone=int(env.sim.wp_model.opt.cone)
        clock=(env.common_step_counter,env._sim_step_counter)
        assert clock==(175,875)
        for rep,shift in enumerate((0,1,1,0)):
            if rep:assert fork.restore()==got
            for label,w,t,a,b in pairs:
                ids=[w]
                for mask in range(98):
                    q=a[None,:21].copy()
                    for bit,(left,right) in enumerate(groups):
                        if mask&(1<<bit):q[0,left:right]=b[left:right]
                    if mask>=16:
                        side,point=divmod(mask-16,41)
                        q=(a if side==0 else b)[None,:21].copy()
                        q[0,2]=float(q[0,2])+(point-20)*5.e-6
                    baseline=q[0,:2].astype(float)
                    q[:,:2]-=q[:,:2].round()*shift
                    np.testing.assert_array_equal(q[0,:2].astype(float)+(baseline.round()*shift),baseline)
                    cpu(data.qpos)[ids]=torch.as_tensor(q,device=env.device)
                    cpu(data.qvel)[ids]=0.;cpu(data.ctrl)[ids]=0.;cpu(data.qacc_warmstart)[ids]=0.
                    torch.cuda.synchronize()
                    env.sim.forward()
                    np.testing.assert_array_equal(grab(data.qpos,ids),q)
                    n=int(data.nacon.numpy()[0]);c=data.contact
                    wid=c.worldid.numpy()[:n]
                    idx=torch.as_tensor(np.flatnonzero(wid==w),device=env.device)
                    pair=grab(c.geom,idx);pos=grab(c.pos,idx);dist=grab(c.dist,idx)
                    addr=grab(c.efc_address,idx)
                    hits=[]
                    for i,(u,v) in enumerate(pair):
                        if meter.floor not in (u,v):continue
                        g=int(v if u==meter.floor else u)
                        if geom[g]!=2:continue
                        hits.append([g,*map(float,pos[i]),float(dist[i]),int(addr[i,0]>=0)])
                    results.append([rep,shift,label,w,t,mask,*map(float,q[0,:3]),sorted(hits)])
                watch(f'第{rep+1}/4轮，{label}，已查询{len(results)}个姿态。')
            assert (env.common_step_counter,env._sim_step_counter)==clock
        payload=dict(queries=results,steps=0,proof=got,groups=groups,clock=clock)
        with gzip.open(dest,'wt') as handle:json.dump(payload,handle,allow_nan=False)
        watch('已完成1176次姿态查询，物理步数为0。')
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
