"""Query head contact geometry at archived solve inputs. No integration, no motor command dispatch."""
from pathlib import Path
import fcntl,hashlib,json,gzip
import numpy as np,torch,warp as wp
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork
from getup_support_credit_device import SolvedFloorLoad

root=Path(__file__).resolve().parents[2]
out=root/'records/evaluations/rise-head-query'
exp=root/'records/experiments'/out.name
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def watch(message):
    print(message,flush=True)
    (exp/'monitor.md').write_text('# 交接前头部接触查询\n\n[试验条件](protocol.md) · [日志](run.log)\n\n'+message+'\n')
def main():
    proj=read(root/'project.json');s=proj['staged_training_request']
    assert s['current_stage']==out.name and s['simulation_running'] and not s['learning_running'] and not s['deployment_authorized_now']
    g=proj['goal_execution']['rise_head_query']
    file=root/g['protocol'];assert sha(file)==g['protocol_sha256']
    cfg=read(file)
    for key,h in cfg['sources'].items():assert sha(root/key)==h,key
    plan=read(root/cfg['source_plan'])
    assert plan['environment']['seed']==1257 and plan['composition']['foot_friction']==1.
    src=root/'records/reports/rise-load-timing'
    meta=read(src/'receipt.json')
    proof=read(root/plan['record']/'handoff.json')
    arrays={}
    for tag,h in meta['traces'].items():
        f=src/(tag+'.npz');assert sha(f)==h
        with np.load(f) as buf:arrays[int(tag)]=dict(buf)
    assert len(arrays)==5
    dest=out/'native.json.gz';assert not dest.exists()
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
        for rep,shift in enumerate(cfg['shifts']):
            if rep:assert fork.restore()==got
            hits=[];frames=[]
            for j in range(6):
                ids=[w for w,z in arrays.items() if j<len(z['q'])]
                for t in range(51):
                    samples=[arrays[w] for w in ids]
                    state=np.stack([z['sub'][j,t,:41] if t<50 else np.r_[z['q'][j,10],z['v'][j,10]] for z in samples])
                    q=state[:,:21].copy();v=state[:,21:]
                    offsets=np.stack([z['q'][j,0,:2].round() for z in samples])*shift
                    q[:,:2]-=offsets
                    np.testing.assert_array_equal(q[:,:2].astype(float)+offsets,state[:,:2].astype(float))
                    # Historical torques are not available for each substep. Use identical zero
                    # inputs for every query. Only geometry and constraint generation are compared.
                    for field,values in [(data.qpos,q),(data.qvel,v)]:
                        cpu(field)[ids]=torch.as_tensor(values,device=env.device)
                    cpu(data.ctrl)[ids]=0.;cpu(data.qacc_warmstart)[ids]=0.
                    torch.cuda.synchronize()
                    env.sim.forward()
                    np.testing.assert_array_equal(grab(data.qpos,ids),q)
                    np.testing.assert_array_equal(grab(data.qvel,ids),v)
                    n=int(data.nacon.numpy()[0]);c=data.contact
                    wid=c.worldid.numpy()[:n]
                    slots=np.flatnonzero(np.isin(wid,ids))
                    idx=torch.as_tensor(slots,device=env.device)
                    pair=grab(c.geom,idx);pos=grab(c.pos,idx);dist=grab(c.dist,idx)
                    dim=grab(c.dim,idx);addr=grab(c.efc_address,idx);nefc=grab(data.nefc,ids)
                    for i,slot in enumerate(slots):
                        a,b=map(int,pair[i])
                        if meter.floor not in (a,b):continue
                        g=b if a==meter.floor else a
                        if geom[g]!=1:continue
                        w=int(wid[slot]);k=ids.index(w)
                        ad=int(addr[i,0])
                        assert ad<0 or ad<int(nefc[k])
                        hits.append([w,j,t,g,*map(float,pos[i]),float(dist[i]),ad,int(dim[i])])
                    for i,w in enumerate(ids):frames.append([w,j,t,int(nefc[i]),*map(float,offsets[i])])
                watch(f'第{rep+1}/4轮，第{j+1}/6组，已查{len(frames)}份姿态。')
            assert (env.common_step_counter,env._sim_step_counter)==clock
            assert len(frames)==1326
            results.append(dict(shift=shift,frames=frames,hits=hits))
        payload=dict(queries=results,steps=0,proof=got,cone=cone,clock=clock,source=meta['traces'])
        with gzip.open(dest,'wt') as handle:json.dump(payload,handle,allow_nan=False)
        watch('已完成5304次姿态查询，物理步数为0。')
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
