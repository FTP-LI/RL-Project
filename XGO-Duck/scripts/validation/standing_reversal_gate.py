"""Online causal reversal gate and world-vertical foot impulse meter."""
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn, vec5


class ReversalGate:
    def __init__(self):
        self.initial = self.previous = None
        self.reversed = self.braked = False
        self.slower = self.faster = 0

    def update(self, rate, left, right):
        last, self.previous = self.previous, rate
        if self.initial is None:
            if abs(rate) >= .3:
                self.initial = 1 if rate > 0 else -1
            return False
        direction = -self.initial
        if direction*rate >= .3:
            self.reversed = True
        if not self.reversed:
            return False
        change = direction*(rate-last)
        self.slower = self.slower+1 if change < 0 and direction*rate > 0 else 0
        self.faster = self.faster+1 if change > 0 and direction*rate >= .3 else 0
        self.braked |= self.slower >= 2
        return self.braked and self.faster >= 2 and min(direction*left,direction*right)>0


@wp.kernel
def accumulate(cone:int, floor:int, nr:wp.array[int], pair:wp.array[wp.vec2i], wid:wp.array[int],
               group:wp.array[int], frames:wp.array[wp.mat33], pos:wp.array[wp.vec3],
               mu:wp.array[vec5], dim:wp.array[int], addr:wp.array2d[int], efc:wp.array2d[float], nj:int,
               centre:wp.array2d[wp.vec3], trunk:int, dt:float, result:wp.array2d[float]):
    s=wp.tid()
    if s>=nr[0]:return
    a=pair[s][0];b=pair[s][1]
    if (a==floor)==(b==floor):return
    g=b;sign=float(1.0)
    if a!=floor:
        g=a;sign=-1.0
    foot=group[g]-2
    if foot<0 or foot>1:return
    w=wid[s]
    v=contact_force_fn(cone,frames,mu,dim,addr,efc,nj,nr,w,s,True)
    if sign*v[2]<=0.0:return
    arm=pos[s]-centre[w,trunk]
    moment=sign*(arm[0]*v[1]-arm[1]*v[0]+v[5])
    wp.atomic_add(result,w,foot,dt*moment)


class PacketMeter:
    def __init__(self, env, meter):
        self.env,self.meter=env,meter
        self.trunk=env.sim.mj_model.body("robot/trunk_base").id
        self.total=wp.zeros((env.num_envs,2),dtype=float,device=meter.device)
        self.step=None
        self.samples=0

    def record(self,k):
        env,meter=self.env,self.meter
        d=env.sim.wp_data
        c=d.contact
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
            if self.step!=k:
                self.step=k
                self.samples=0
                self.total.zero_()
            wp.launch(accumulate,dim=meter.capacity,inputs=[env.sim.wp_model.opt.cone,meter.floor,d.nacon,c.geom,
                      c.worldid,meter.kinds,c.frame,c.pos,c.friction,c.dim,c.efc_address,d.efc.force,d.njmax,
                      d.subtree_com,self.trunk,env.sim.mj_model.opt.timestep,self.total],device=meter.device)
            self.samples+=1

    def previous(self,k,w):
        assert self.step==k-1 and self.samples==5,(self.step,k,self.samples)
        left,right=wp.to_torch(self.total)[w].cpu().tolist()
        a,b,c,d=self.env.sim.data.qpos[w,3:7].cpu().tolist()
        z=np.array([2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)])
        rate=float(z@self.env.sim.data.qvel[w,3:6].cpu().numpy())
        return rate,left,right
