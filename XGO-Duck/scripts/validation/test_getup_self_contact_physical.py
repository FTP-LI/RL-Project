"""Isolate the self-contact penalty against two raw paths and an accepted-route reference."""
import fcntl
from contextlib import nullcontext
import time
from plan_getup_collision_aware import SelfContact
import plan_getup_support_waypoints as waypoint_solver
import finish_getup_stance_height as height_solver
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import test_roll_entry_knee_pulse as base
from local_getup_scale import gpu_sample
from screen_getup_upright_stance import solve
from plan_getup_support_waypoints import solve_path
from finish_getup_stance_height import extend
from check_getup_waypoint_segments import inspect,retime

route=base.route
KEY='getup_self_contact_physical'
STAGE=KEY.replace('_','-')
PLAN=route.ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=route.ROOT/'records/reports'/STAGE
ROLES=(route.ROLES[0],'raw-path-first','raw-path-repeat','self-contact-aware')
LABELS=dict(route.reference.LABELS,**{'raw-path-first':'原路径第一遍','raw-path-repeat':'原路径第二遍','self-contact-aware':'增加自身碰撞约束'})
START,END=175,601


def collect(env,cfg,actors,folder,observer,watch,ledger):
    snap=None;entries=iter(ROLES);proofs={};checks=[];receipts=[];cache={}
    term=env.action_manager.get_term('joint_pos');crit=cfg['environment']['criteria']
    lower=crit['nominal_height_m']-crit['height_tolerance_m']
    class Fork(route.release.recorder.Composition):
        def action(self,k,sensed,previous):
            nonlocal snap
            if k==100:self.support_role=next(entries)
            if k==START:
                if snap is None:
                    info=gpu_sample();fraction=cfg['composition']['observer']['gpu_memory_fraction_limit']
                    snap=base.StandingFork(env,self,actors['getup'],int((info['total_mib']*fraction-info['used_mib'])*1024**2))
                assert snap.control is self,'controller object changed between branches'
                proof=snap.restore()
                assert proof['physical']['counters']==[START,START*5] and all(v==proof for v in proofs.values())
                proofs[self.support_role]=proof;sensed.copy_(env.obs_buf['actor']);previous.copy_(term.previous_target)
                route.write(folder/self.support_role/'before-rise.json',proof)
            return super().action(k,sensed,previous)
    class Supported(route.PlantedShift):
        def __call__(self,env,k,action,previous,meter):
            original=super().__call__(env,k,action,previous,meter)
            role=self.folder.parent.name
            if role==ROLES[0]:return original
            if k==START:
                self.support_paths={}
                for item in self.selection:
                    w=item['scene'];q=env.sim.data.qpos[w].detach().cpu().numpy().astype(float)
                    if not (25<=item['initial_tilt_deg']<=40 and abs(q[2]-crit['nominal_height_m'])<=crit['height_tolerance_m']):continue
                    # Prefer both planted soles. Permit the less-loaded foot to shift only if needed.
                    choice=int(np.argmin(item['head_left_right_bw'][1:]))
                    aware=role==ROLES[-1]
                    key=(aware,choice,q.tobytes())
                    if key not in cache:
                        for move in (None,choice):
                            endpoint,target=solve(self.model,self.data,q,self.addr,self.normals,
                                np.array(cfg['policy_home']['stand-and-base']),crit['nominal_height_m'],
                                adapt_height=True,adapt_pitch=True,adapt_roll=True,mobile_foot=move)
                            if endpoint['eligible']:break
                        itemcheck=dict(endpoint=int(endpoint['eligible']),mobile_foot=move,activated=False)
                        poses=None
                        if endpoint['eligible']:
                            guard=SelfContact(self.model,self.data,q) if aware else None
                            with guard.apply(waypoint_solver) if aware else nullcontext():
                                _,path=solve_path(self.model,self.data,q,target,clearance=True)
                            last=inspect(self.model,self.data,path[-1])
                            if last['height_mm']<1000*lower or (last['margin_mm'] or 0)<5:
                                with guard.apply(height_solver) if aware else nullcontext():
                                    path=np.concatenate([path,extend(self.model,self.data,path[-1],lower)])
                            last=inspect(self.model,self.data,path[-1]);poses,_=retime(path)
                            itemcheck.update(controls=len(poses)-1,height_mm=float(last['height_mm']),tilt_deg=float(last['tilt_deg']),margin_mm=last['margin_mm'])
                            itemcheck['activated']=bool(len(poses)-1<=self.plan['max_motion_controls'] and
                                last['height_mm']>=1000*lower and last['tilt_deg']<=15 and (last['margin_mm'] or 0)>=5)
                        cache[key]=(itemcheck,poses)
                    cached,poses=cache[key];entry=dict(role=role,world=w,**cached);checks.append(entry)
                    # Each completed geometry solve is real progress within the same physics step.
                    observer.last_progress=time.monotonic()
                    with observer.lock:
                        observer.state['path_planning']=dict(role=role,control=k,last_world=w,
                            solved=sum(r['role']==role for r in checks))
                    assert observer.check(force=True),observer.refusal
                    if not entry['activated']:continue
                    joints=torch.tensor(poses[:,self.addr],dtype=previous.dtype,device=env.device)
                    self.support_paths[w]=(joints,previous[w].clone()-joints[0])
                    np.savez_compressed(self.folder/f'supported-rise-{w}.npz',planned_qpos=poses)
                    entry['activated']=True
                print('SUPPORTED_PATH_SELECTION',role,[r for r in checks if r['role']==role],flush=True)
            if not getattr(self,'support_paths',None):return original
            commands={} if original is None else dict(zip(*original))
            for w,(path,preload) in self.support_paths.items():
                if action.mode[w]!=0:continue
                elapsed=k-START
                want=path[min(elapsed,len(path)-1)]+preload*max(0.,1-elapsed/20)
                want=want.clamp(self.limits[:,0],self.limits[:,1])
                sent=previous[w]+(want-previous[w]).clamp(-.04,.04)
                before=commands[w]+self.home if w in commands else (self.home+action.raw[w]).clamp(self.limits[:,0],self.limits[:,1])
                receipts.append(dict(role=role,world=w,control=k,peak_difference_rad=float((sent-before).abs().max()),
                                     target_rad=sent.cpu().tolist()))
                commands[w]=sent-self.home
            if not commands:return None
            return list(commands),torch.stack(list(commands.values()))
    with patch.object(route.release.recorder,'Composition',Fork),patch.object(route,'PlantedShift',Supported),patch.object(route,'ROLES',ROLES):
        route.collect(env,cfg,actors,folder,observer,watch,ledger)
    for filename,data,key in [('supported-selection.json',checks,'support_selection_sha256'),('supported-receipts.json',receipts,'support_receipts_sha256')]:
        p=folder/filename;route.write(p,data);ledger[key]=route.sha(p)
    ledger['support_fork']=proofs


def main():
    if not PLAN.exists():
        project=route.read(route.PROJECT);prior=project['goal_execution'][route.KEY]
        cfg=route.read(route.PLAN,prior['protocol_sha256'])
        for a,b in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            slots=cfg[a][b];slots.update(dict.fromkeys(ROLES,slots[ROLES[0]]))
        cap=100+len(ROLES)*(END-100)
        cfg.update(stage=STAGE,record='records/evaluations/'+STAGE,maximum_unique_controls=cap,maximum_physics_substeps=5*cap,
            maximum_control_transitions=896*cap,support_path=dict(original_reference=ROLES[0],prior_controller_repeats=list(ROLES[1:3]),only_change='additional self-collision penalty',fork=START,actuation='joint position only',onset=START,stop=550))
        cfg['environment']['run_id']=STAGE;cfg['composition']['maximum_controls']=END;cfg['standing_pair']['roles']=list(ROLES)
        cfg['solver_comparison']['maximum_solver_launches']=500+len(ROLES)*route.matched.solve_count(END)
        for name in ('screen_getup_upright_stance','plan_getup_support_waypoints','finish_getup_stance_height','check_getup_waypoint_segments','plan_getup_collision_aware','test_getup_self_contact_physical'):
            p=Path(__file__).with_name(name+'.py');cfg['references'][route.rel(p)]=route.sha(p)
        REPORT.mkdir(exist_ok=True);route.write(PLAN,cfg)
        project['goal_execution'][KEY]=dict(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,project)
    with patch.multiple(base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        base.main()


if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
