"""Drive only position targets along a geometry-checked pivot; the base remains freely simulated."""
import json
import math
import numpy as np
import mujoco
import torch
import warp as wp
from check_getup_planted_shift import solve_posture


class PlantedShift:
    def __init__(self,env,plan,folder,stand_actor=None):
        self.model=env.sim.mj_model;self.data=mujoco.MjData(self.model)
        self.plan=plan['left_hip']['pivot'];self.folder=folder
        names=plan['walking']['joint_names']
        self.addr=[self.model.jnt_qposadr[self.model.joint('robot/'+n).id] for n in names]
        self.home=torch.tensor(plan['environment']['model_home'],device=env.device)
        self.limits=torch.tensor(plan['environment']['joint_limits'],device=env.device)
        self.paths={};self.selection=[];self.journal=[];self.stopped=set()
        self.stand_actor=stand_actor
        self.stand_home=torch.tensor(plan['policy_home']['stand-and-base'],device=env.device)
        self.handoff=plan['left_hip'].get('stand_entry',{})
        self.stand_history={};self.entries=[]
        self.normals=np.array(self.plan['sole_normal_local'])

    def __call__(self,env,k,action,previous,meter):
        start=self.plan['control']
        if k<start:return None
        if k==start:
            q=env.sim.data.qpos
            tilt=torch.rad2deg(torch.acos((1-2*(q[:,4].square()+q[:,5].square())).clamp(-1,1)))
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                meter.capture()
            load=wp.to_torch(meter.normal)[:,1:4]/meter.weight
            select=(tilt>=self.plan['tilt_deg'])&(load>self.plan['minimum_each_load_bw']).all(1)
            ids=torch.where(select & torch.as_tensor(action.mode==0,device=env.device))[0].tolist()
            for w in ids:
                ref=q[w].detach().cpu().numpy().astype(float)
                row,_,checks,poses=solve_posture(self.model,self.data,ref,self.addr,self.normals,pivot=True,full_range=True,generate_path=True)
                eligible=poses is not None and max(r['foot_floor_delta_mm'] for r in checks)<=.5 and max(r['foot_position_error_mm'] for r in checks)<=.5
                duration=0 if not eligible else math.ceil(checks[0]['minimum_path_seconds']/.02)
                eligible=eligible and duration<=self.plan['max_motion_controls']
                self.selection.append(dict(scene=w,**row,eligible=bool(eligible),duration_controls=duration,
                    initial_tilt_deg=float(tilt[w]),head_left_right_bw=load[w].cpu().tolist()))
                if eligible:
                    path=torch.tensor(poses[:,self.addr],device=env.device,dtype=previous.dtype)
                    self.paths[w]=(path,duration,previous[w].clone()-path[0],float(tilt[w]))
                    np.savez_compressed(self.folder/f'pivot-path-{w}.npz',physical_qpos=poses)
            print('PIVOT',len(ids),'screened;',len(self.paths),'active',flush=True)
        if not self.paths:return None
        ids=[];values=[];t=k-start
        for w,(path,duration,preload,initial_tilt) in self.paths.items():
            if w in self.stopped or action.mode[w]!=0:continue
            q=env.sim.data.qpos[w]
            tilt=float(torch.rad2deg(torch.acos((1-2*(q[4].square()+q[5].square())).clamp(-1,1))))
            abort=t>=15 and tilt>initial_tilt+self.plan['max_tilt_increase_deg']
            handoff_at=duration+self.plan['hold_controls']
            if self.stand_actor is not None and t==handoff_at and not abort:
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                    meter.capture()
                feet=(wp.to_torch(meter.normal)[w,2:4]/meter.weight).cpu().tolist()
                omega=float(action.actor_input[w,:3].norm())
                accepted=min(feet)>self.handoff['each_foot_min_bw'] and tilt<=self.handoff['tilt_deg'] and omega<=self.handoff['angular_speed_rad_s']
                self.entries.append(dict(scene=w,control=k,tilt_deg=tilt,observed_angular_speed=omega,feet_bw=feet,accepted=accepted))
                if accepted:self.stand_history[w]=torch.zeros_like(self.home)
            extended=w in self.stand_history and k<self.handoff['end_control']
            if abort or (not extended and t>=handoff_at+self.plan['return_controls']):
                self.stopped.add(w);continue
            if t<=duration:
                point=(len(path)-1)*t/duration;i=min(int(point),len(path)-2)
                wanted=torch.lerp(path[i],path[i+1],point-i)+preload*max(0.,1-t/20)
            elif t<duration+self.plan['hold_controls']:
                wanted=path[-1]
            else:
                parent=self.home+action.raw[w]
                if extended:
                    from getup_value_bootstrap import td
                    x=action.actor_input[w:w+1].clone()
                    x[:,6:20]+=self.home-self.stand_home
                    x[:,34:48]=self.stand_history[w];x[:,48:]=0.
                    raw=self.stand_actor(td('actor',x))[0]
                    self.stand_history[w]=raw.clone()
                    parent=self.stand_home+raw
                alpha=(t-duration-self.plan['hold_controls']+1)/self.plan['return_controls']
                wanted=torch.lerp(path[-1],parent,min(1.,alpha))
            projected=wanted.clamp(self.limits[:,0],self.limits[:,1])
            applied=previous[w]+(projected-previous[w]).clamp(-.04,.04)
            ids.append(w);values.append(applied-self.home)
        if not ids:return None
        sent=torch.stack(values)
        self.journal.append(dict(control=k,scenes=ids,raw=sent.cpu().tolist()))
        return ids,sent

    def save(self):
        if self.stand_actor is not None:(self.folder/'stand-entry.json').write_text(json.dumps(self.entries,indent=2))
        (self.folder/'pivot-control.json').write_text(json.dumps(dict(selection=self.selection,rows=self.journal),indent=2))
