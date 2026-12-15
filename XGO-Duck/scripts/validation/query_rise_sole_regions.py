"""Query left sole geometry at archived solve inputs. No integration, no motor command dispatch."""
from pathlib import Path
import fcntl,hashlib,json,gzip
import numpy as np,torch,warp as wp
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork
from getup_support_credit_device import SolvedFloorLoad

root=Path(__file__).resolve().parents[2]
out=root/'records/evaluations/rise-sole-regions'
exp=root/'records/experiments'/out.name
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def watch(message):
    print(message,flush=True)
    with (exp/'progress.log').open('a') as f:f.write(message+'\n')
    (exp/'monitor.md').write_text('# 677号历史左脚接触几何查询\n\n[试验条件](protocol.md) · [逐段记录](progress.log)\n\n'+message+'\n')
def main():
    proj=read(root/'project.json');s=proj['staged_training_request']
    assert s['current_stage']==out.name and s['simulation_running'] and not s['learning_running'] and not s['deployment_authorized_now']
    g=proj['goal_execution']['rise_sole_regions']
    file=root/g['protocol'];assert sha(file)==g['protocol_sha256']
    cfg=read(file)
    for key,h in cfg['sources'].items():assert sha(root/key)==h,key
    plan=read(root/cfg['source_plan'])
    assert plan['environment']['seed']==1257 and plan['composition']['foot_friction']==1.
    proof=read(root/plan['record']/'handoff.json')
    past=root/'records/reports/rise-fixed-sole-677'
    pairs=[]
    for tag in cfg['tags']:
        with np.load(past/('exact-'+tag+'.npz')) as z:
            for num,(x,y) in enumerate([(0,1),(3,2)],1):
                for i in (3,4):pairs.append((tag+str(num),677,i+10,z['sub'][x,i,:21],z['sub'][y,i,:21]))
    groups=[(0,2),(2,3),(3,7),(7,9),(9,10),(10,11),(11,12),(12,21)]
    singles=sorted({0,255,*[1<<j for j in range(8)],*[255^(1<<j) for j in range(8)]})
    dest=out/'geometry.json.gz';assert not dest.exists()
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
        for rep in range(2):
            if rep:assert fork.restore()==got
            for label,w,t,a,b in pairs[::1-2*rep]:
                ids=[w]
                masks=range(256) if label.endswith('a1') and t==14 else singles
                for mask in masks[::1-2*rep]:
                    q=a[None,:21].copy()
                    for bit,(left,right) in enumerate(groups):
                        if mask&(1<<bit):q[0,left:right]=b[left:right]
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
                    results.append([rep,label,w,t,mask,*map(float,q[0,:2]),sorted(hits)])
                watch(f'第{rep+1}/2轮，{label}，{4*t}ms，已查询{len(results)}个姿态。')
            assert (env.common_step_counter,env._sim_step_counter)==clock
        payload=dict(queries=results,steps=0,proof=got,groups=groups,clock=clock)
        with gzip.open(dest,'wt') as handle:json.dump(payload,handle,allow_nan=False)
        assert len(results)==3056
        watch('已完成3056次姿态查询，物理步数为0。')
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
