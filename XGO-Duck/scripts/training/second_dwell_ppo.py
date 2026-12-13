"""Paired finite-horizon PPO on six independent post-rise entries, simulation only."""
import csv, json, hashlib, fcntl, sys, time
from pathlib import Path
from copy import deepcopy
from dataclasses import fields
from unittest.mock import patch
import torch
import numpy as np
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import JointPositionActionCfg
from getup_support_credit_device import SolvedFloorLoad
from common_walk_startup import make_actor
from walk_backward_value import SharedBackwardValue
from walk_backward_ppo import actor_mean, action_and_log_prob
from walk_backward_export import export_walking_actor
from screen_getup_terminal_height_reserve import ROOT,checked,geometry

DEV="cuda:0"
STAGE="getup-second-dwell-training"
OUT=ROOT/"records/experiments"/STAGE
REPORT=ROOT/"records/reports"/STAGE
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)
def progress(**kw):
    print("PROGRESS",time.strftime("%FT%T%z"),kw,flush=True)
    save(OUT/"live.json",dict(timestamp=time.time(),run=STAGE,**kw))

PLAN_FILE=ROOT/"configs/experiments/getup_second_dwell_training.json"
PLAN=read(PLAN_FILE)
CFG=read(checked(ROOT/"configs/experiments/getup_second_dwell.json",PLAN["parent"]))
GATE=read(checked(REPORT.parent/"getup-second-dwell/gate-review.json",PLAN["gate"]))
assert GATE["eligible"] and GATE["common_gains"]==[176,677]
FILES=read(ROOT/"artifacts/delivery/walking-simulation.json")["models"]["base"]["files"]
PT=checked(ROOT/FILES["pt"]["path"],FILES["pt"]["sha256"])
MODEL=CFG["models"]["stand-and-base"]
assert MODEL["model_sha256"]==FILES["onnx"]["sha256"]

def restore():
    weights=torch.load(PT,weights_only=True,map_location="cpu")
    actor=make_actor(MODEL,DEV)
    for name,t in actor.state_dict().items():
        torch.testing.assert_close(t.cpu(),weights["actor_state_dict"][name],atol=1e-6,rtol=1e-6)
    actor.load_state_dict(weights["actor_state_dict"])
    actor.mlp.requires_grad_(True)
    critic=SharedBackwardValue(42,DEV)
    critic.load_state_dict(weights["critic_state_dict"])
    def adam(net,kind):
        op=torch.optim.Adam(net.parameters())
        op.load_state_dict(weights[kind+"_optimizer_state_dict"])
        assert len(op.state)==8
        for group in op.param_groups:group["lr"]=PLAN[kind+"_lr"]
        return op
    return actor,critic,adam(actor.mlp,"actor"),adam(critic,"critic")

class Batch:
    def __init__(self):
        rows=[]
        for name,h in PLAN["entries"].items():
            with np.load(checked(OUT/name,h)) as z:
                assert int(z["seed"]) in (1262,1263)
                row={k:z[k] for k in ("qpos","qvel","actor","previous","history","loads","head","step")}
                row["expected"]=z["controls"][int(z["step"])-551]
                row["after"]=z["trajectory"][(int(z["step"])-175)*5+4]
                rows.append(row)
        self.n=PLAN["worlds"]
        assert len(rows)==6 and self.n%6==0
        tensor=lambda x:torch.as_tensor(x,device=DEV,dtype=torch.float32)
        self.entry={k:tensor(np.stack([r[k] for r in rows])).repeat((self.n//6,)+(1,)*rows[0][k].ndim) for k in rows[0]}
        self.motor={}
        motors=[]
        for name,h in PLAN["motor"].items():
            with np.load(checked(OUT/name,h)) as z:
                items={k:z[k] for k in z.files if k.startswith("0.")}
                items["0.ring._buffer"]=np.roll(items["0.ring._buffer"],-int(items["0.ring._pointer"]),axis=0)
                np.testing.assert_array_equal(rows[len(motors)]["qpos"],z["initial_position"])
                motors.append(items)
        for key in motors[0]:
            if key.endswith("_pointer"):self.motor[key]=0
            elif key.endswith("_buffer"):
                self.motor[key]=torch.as_tensor(np.tile(np.concatenate([r[key] for r in motors],axis=1),(1,self.n//6,1)),device=DEV)
            else:
                v=np.concatenate([r[key] for r in motors])
                self.motor[key]=torch.as_tensor(np.tile(v,(self.n//6,)+(1,)*(v.ndim-1)),device=DEV)
        self.home=tensor(CFG["policy_home"]["stand-and-base"])
        self.delta=tensor(CFG["environment"]["model_home"])-self.home
        self.limits=tensor(CFG["environment"]["joint_limits"])
        setup=geometry.configured(CFG)
        act=setup.actions["joint_pos"]
        setup.actions["joint_pos"]=JointPositionActionCfg(**{f.name:deepcopy(getattr(act,f.name)) for f in fields(JointPositionActionCfg) if f.init})
        setup.scene.num_envs=self.n
        for ev in setup.events.values():
            if ev is not None and "pose_codes" in ev.params:ev.params["pose_codes"]=[ev.params["pose_codes"][0]]*self.n
        setup.seed=PLAN["check_seed"]
        assert not setup.auto_reset and setup.decimation==5 and setup.sim.mujoco.timestep==.004
        self.env=env=ManagerBasedRlEnv(cfg=setup,device=DEV,render_mode=None)
        self.action=env.action_manager.get_term("joint_pos")
        names=CFG["walking"]["joint_names"]
        assert [names[i] for i in (3,11,12)]==["left_knee","right_hip_pitch","right_knee"]
        self.feet=[env.sim.mj_model.site("robot/"+s+"_foot").id for s in ("left","right")]
        self.meter=SolvedFloorLoad(env,single_foot_minimum=.10,both_feet_minimum=.20)

    def resume_motor(self):
        # Ring pointers differ per entry. Rotate the stored commands so column zero is newest in every row.
        actuator,=self.env.scene["robot"].actuators
        delay=actuator._delay_buffer
        ring=delay._buffer
        for k,a in self.motor.items():
            if k.endswith("_pointer"):
                ring._pointer=0
                continue
            _,part,attr=k.split(".")
            obj={"bam":actuator._bam_model.actuator,"lag":delay,"ring":ring}[part]
            dest=getattr(obj,attr)
            if dest is None:setattr(obj,attr,a.clone())
            else:
                assert a.shape==dest.shape,(k,a.shape,dest.shape)
                dest.copy_(a)

    @torch.no_grad()
    def run(self,actor,seed,steps,noise,label):
        env=self.env
        g=torch.Generator(device=DEV).manual_seed(seed)
        env.reset(seed=seed)
        data=env.sim.data
        e=self.entry
        data.qpos.copy_(e["qpos"])
        data.qpos[:,:2]=env.scene.env_origins[:,:2]
        data.qvel.copy_(e["qvel"])
        env.episode_length_buf.copy_((e["step"]-1).long())
        env.sim.forward()
        self.resume_motor()
        x,prev,hist,loads,head=e["actor"],e["previous"],e["history"],e["loads"],e["head"].bool()
        native=env.sim.step
        counter=0
        def solve(*a,**kw):
            nonlocal counter
            ret=native(*a,**kw)
            counter+=1
            if counter%5==0:
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(DEV)),sync_enter=True,sync_exit=True):
                    self.meter.capture()
            return ret
        gap=[];store={};poses=[];checks=[]
        # One deterministic lead-in gives the critic measured contacts, without a fabricated initial row.
        with patch.object(env.sim,"step",solve):
            for t in range(-1,steps):
                obs=x.clone()
                obs[:,6:20]+=self.delta
                obs[:,34:48]=hist
                obs[:,48:]=0
                if len(gap)==3:
                    change=((gap[2]-gap[1]>.04)&(gap[1]-gap[0]>.04)).any(1)
                    obs[:,[37,46]]=torch.where(change[:,None],(prev-self.home)[:,[3,12]],hist[:,[3,12]])
                mean=actor_mean(actor,obs)
                if noise and t>=0:raw,lp=action_and_log_prob(mean,PLAN["sigma"],g)
                else:raw,lp=mean,mean[:,0]*0
                dest=(self.home+raw).clamp(self.limits[:,0],self.limits[:,1])
                sent=prev+(dest-prev).clamp(-.04,.04)
                rate=(-obs[:,5]*obs[:,1]+obs[:,4]*obs[:,2])/obs[:,4:6].norm(dim=1).clamp_min(1e-6)
                offset=-rate.sign()*(.02*(rate.abs()-.30)).clamp(0,.04)
                hip=(sent[:,11]+offset).clamp(*self.limits[11])
                sent[:,11]=torch.where((~head)&(loads[:,1:].amin(1)>=.1),prev[:,11]+(hip-prev[:,11]).clamp(-.04,.04),sent[:,11])
                gap.append((self.home+raw-sent).abs()[:,[3,12]])
                del gap[:-3]
                if t<0:
                    first_error=float((sent-e["expected"]).abs().max())
                    if label.startswith(("pilot","sample","parent")):assert first_error<2e-5,first_error
                else:
                    # Flat ground. The two missing critic terms are world z at the foot sites.
                    c=native_obs["critic"].clone()
                    assert c.shape==(self.n,75)
                    c[:,37:51]=obs[:,34:48]
                    c[:,51:54]=0
                    c[:,64:74]=0
                    crit=torch.cat([c[:,:54],data.site_xpos[:,self.feet,2],c[:,54:74],c.new_full((self.n,1),1-t/steps)],1)
                native_obs,_,done,timeout,_=env.step((sent-self.action._offset)/self.action._scale)
                checks.append(torch.stack([(sent-self.action._processed_actions).abs().max(),(done|timeout).float().max()]))
                loads=wp.to_torch(self.meter.normal)[:,1:4]/self.meter.weight
                head=env.scene["head_ground_contact"].data.found.reshape(self.n,-1).any(1)
                hist,prev,x=raw,sent,native_obs["actor"]
                q=data.qpos
                poses.append(q[:6].clone())
                if t<0:first_physical=float((q[:,7:]-e["after"][:,7:]).abs().max())
                if t>=0:
                    speed=data.qvel[:,3:6].norm(dim=1)
                    tilt=(1-2*q[:,4:6].square().sum(1)).clamp(-1,1).acos().rad2deg()
                    both=(loads[:,1:].amin(1)>=.10)&(~head)
                    stable=both&(q[:,2]>=.11916)&(tilt<=15)&(speed<=1.)
                    over=(speed-1).clamp(0,5)*both*(t<25)
                    # One extra term only. The two rewards share the same sampled state and physical command.
                    reward=.02*(stable.float()+.5*both.float()-tilt.clamp_max(45)/45-.1*speed.clamp_max(6))
                    row=dict(speed=speed,tilt=tilt,stable=stable,over=over,both=both,height=q[:,2].clone())
                    if noise:row.update(obs=obs,crit=crit,raw=raw,lp=lp,mean=mean,reward=reward)
                    for k,v in row.items():store.setdefault(k,[]).append(v)
                if (t+1)%32==0 or t==steps-1:progress(phase=label,seed=seed,step=t+1,steps=steps)
        self.meter.check()
        assert counter==5*(steps+1)
        errs=torch.stack(checks).amax(0)
        assert errs[0]<1e-5 and not errs[1],errs
        a={k:torch.stack(v) for k,v in store.items()}
        assert all(torch.isfinite(v).all() for v in a.values())
        pose=torch.stack(poses)
        pose[:,:,:2]-=env.scene.env_origins[None,:6,:2]
        np.savez_compressed(OUT/(label+".npz"),poses=pose.cpu().numpy(),**{k:v[:,:6].cpu().numpy() for k,v in a.items() if v.ndim==2})
        stat=dict(label=label,step_count=steps,worlds=self.n,first_joint_difference=first_physical,first_delta=first_error,motor_error=float(errs[0]),
            over_count=int((a["over"]>0).sum()),over_mean=float(a["over"][:25].mean()),
            stable_fraction=float(a["stable"].float().mean()),tilt_max=float(a["tilt"].max()),peak_memory_mib=torch.cuda.max_memory_allocated()/2**20)
        if steps>=150:
            suffix=a["stable"].flip(0).int().cumprod(0).sum(0)
            stat.update(hold150=int((suffix>=150).sum()),suffix_ms=float(suffix.float().mean()*20),
                entry_hold150=[int((suffix[i::6]>=150).sum()) for i in range(6)])
        progress(**stat)
        save(OUT/(label+".json"),stat)
        return a,stat

def optimize(actor,critic,op,vop,b,seed,arm):
    # One fresh, shared on-policy batch. Finite returns end at the last scored command.
    from torch.distributions import Normal
    from getup_ppo_math import finite_gae
    reward=b["reward"].clone()
    if arm=="candidate":reward-=PLAN["penalty"]*b["over"]
    done=torch.zeros_like(reward,dtype=torch.bool)
    done[-1]=True
    _,ret=finite_gae(reward,torch.zeros_like(reward),done,torch.zeros_like(reward[0]),.99,1.)
    ret=ret.flatten()
    flat={k:v.flatten(0,1) for k,v in b.items()}
    obs=flat["obs"]
    gen=torch.Generator(device=DEV).manual_seed(seed+100)
    # Fit the inherited critic independently. Its long-horizon predictions do not baseline this short policy step.
    def indices():
        yield from torch.randperm(len(ret),device=DEV,generator=gen).chunk(PLAN["minibatches"])
    for _ in range(PLAN["epochs"]):
        for ix in indices():
            vop.zero_grad(set_to_none=True)
            loss=(critic(flat["crit"][ix]).flatten()-ret[ix]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(),1.,error_if_nonfinite=True)
            vop.step()
    with torch.no_grad():
        # Compare each return with the other 255 explorations of the same entry and time.
        grouped=ret.reshape(PLAN["steps"],-1,6)
        adv=(grouped-(grouped.sum(1,keepdim=True)-grouped)/(grouped.shape[1]-1)).flatten()
        adv=(adv-adv.mean())/adv.std().clamp_min(1e-7)
    sigma=PLAN["sigma"]
    it=0
    for epoch in range(PLAN["epochs"]):
        for ix in indices():
            op.zero_grad(set_to_none=True)
            mu=actor_mean(actor,obs[ix])
            lp=Normal(mu,sigma,validate_args=False).log_prob(flat["raw"][ix]).sum(1)
            ratio=(lp-flat["lp"][ix]).exp()
            clip=PLAN["clip"]
            loss=-torch.minimum(ratio*adv[ix],ratio.clamp(1-clip,1+clip)*adv[ix]).mean()
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(actor.parameters(),.5,error_if_nonfinite=True)
            op.step()
            it+=1
            with torch.no_grad():
                delta=actor_mean(actor,obs)-flat["mean"]
                kl=float(.5*(delta/sigma).square().sum(1).mean())
                row=dict(seed=seed,arm=arm,minibatch=it,kl=kl,peak_rad=float(delta.abs().max()),loss=float(loss.detach()),grad=float(norm))
                append(OUT/"progress.csv",row)
                if it%4==0:
                    progress(**row)
                    live_curve()
                assert kl<PLAN["max_kl"] and row["peak_rad"]<.04,row
    name=arm+"-"+str(seed)
    path=OUT/(name+".pt")
    assert not path.exists()
    torch.save(dict(actor_state_dict=actor.state_dict(),critic_state_dict=critic.state_dict(),
                    actor_optimizer_state_dict=op.state_dict(),critic_optimizer_state_dict=vop.state_dict(),
                    minibatches=it,seed=seed,parent=FILES["pt"]["sha256"],arm=arm),path)
    restored=torch.load(path,map_location=DEV,weights_only=True)
    assert all(torch.equal(t,restored["actor_state_dict"][key]) for key,t in actor.state_dict().items())
    exported=export_walking_actor(actor,ROOT/MODEL["model"],MODEL["model_sha256"],OUT/(name+".onnx"),
                                  obs[::max(len(obs)//128,1)].cpu().numpy())
    return dict(**exported,checkpoint_sha256=digest(path),minibatches=it,kl=kl)

def append(path,row):
    new=not path.exists()
    with path.open("a",newline="") as f:
        w=csv.DictWriter(f,fieldnames=row)
        if new:w.writeheader()
        w.writerow(row)

def train(sim,parent):
    proof=read(OUT/"observer.json")
    assert proof["plan"]==digest(PLAN_FILE) and proof["script"]==digest(Path(__file__))
    assert read(OUT/"pilot.json")["tilt_max"]<45 and not (OUT/"progress.csv").exists()
    records=[]
    for label in ["parent","parent-repeat"]:
        _,stat=sim.run(parent,PLAN["replay_seed"],PLAN["eval_steps"],False,label)
        records.append(stat)
        append(REPORT/"matched.csv",stat)
    for seed in PLAN["seeds"]:
        batch,s=sim.run(parent,seed,PLAN["steps"],True,"sample-"+str(seed))
        assert s["tilt_max"]<45 and s["over_count"]>0
        for arm in ("control","candidate"):
            actor,critic,op,vop=restore()
            torch.testing.assert_close(actor_mean(actor,batch["obs"][0]),batch["mean"][0],atol=1e-6,rtol=1e-6)
            info=optimize(actor,critic,op,vop,batch,seed,arm)
            label=arm+"-"+str(seed)
            save(OUT/(label+"-export.json"),info)
            _,stat=sim.run(actor,PLAN["replay_seed"],PLAN["eval_steps"],False,label)
            records.append(stat)
            append(REPORT/"matched.csv",stat)
            save(REPORT/"paired.json",records)
            assert stat["stable_fraction"]>=min(r["stable_fraction"] for r in records[:2])-.05
    assert digest(PT)==FILES["pt"]["sha256"]
    progress(phase="budget-complete",actors=6,updates_each=1)

def live_curve():
    with (OUT/"progress.csv").open() as f:rows=list(csv.DictReader(f))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="245"><rect width="800" height="245" fill="white"/>',
         '<g font-family="Arial" font-size="14" fill="#1e3152"><text x="14" y="21">Policy KL by optimizer step   |   blue = control   orange = candidate</text>']
    peak=max(.00001,max(float(r["kl"]) for r in rows))
    for i,s in enumerate(PLAN["seeds"]):
        x=78+i*245
        for h in range(3):
            y=44+h*82
            svg.append(f'<path d="M{x} {y}h210" stroke="#d9e4ed"/>')
            if not i:svg.append(f'<text x="5" y="{y+5}">{peak*(2-h)/2:.5f}</text>')
        for arm,color in [("control","#1763a0"),("candidate","#cc580a")]:
            pts=" ".join(f'{x+int(r["minibatch"])*13},{208-164*float(r["kl"])/peak}' for r in rows if int(r["seed"])==s and r["arm"]==arm)
            if pts:svg.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2" fill="none"/>')
        svg.append(f'<text x="{x+38}" y="231">{s}  |  steps 1-16</text>')
    (OUT/"progress.svg").write_text("".join(svg)+"</g></svg>")

def main():
    mode=sys.argv[1]
    assert mode in ["pilot","train"]
    actor,critic,_,_=restore()
    sim=Batch()
    try:
        if mode=="pilot":
            a,s=sim.run(actor,PLAN["check_seed"],PLAN["steps"],True,"pilot")
            assert s["first_joint_difference"]<.012 and s["over_count"]>0 and s["tilt_max"]<45
            print("PILOT_OK",float(critic(a["crit"]).detach().abs().max()),flush=True)
        else:train(sim,actor)
    finally:sim.env.close()
if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
