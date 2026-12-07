"""Record all floor forces in world coordinates to check horizontal impulse and COM momentum."""
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn,vec5


@wp.kernel
def world_forces(cone:int,floor:int,count:wp.array[int],pairs:wp.array[wp.vec2i],worlds:wp.array[int],
                 kinds:wp.array[int],pos:wp.array[wp.vec3],frame:wp.array[wp.mat33],friction:wp.array[vec5],
                 dim:wp.array[int],adr:wp.array2d[int],forces:wp.array2d[float],njmax:int,result:wp.array2d[float]):
    i=wp.tid();result[i,0]=-1.
    if i>=count[0]:return
    pair=pairs[i]
    if (pair[0]==floor)==(pair[1]==floor):return
    other=pair[1];sign=1.
    if pair[1]==floor:other=pair[0];sign=-1.
    kind=kinds[other]
    if kind<0:return
    local=contact_force_fn(cone,frame,friction,dim,adr,forces,njmax,count,worlds[i],i,False)
    if local[0]<=0.:return
    force=(wp.spatial_top(local)@frame[i])*sign
    result[i,0]=float(kind);result[i,4]=local[0]
    for j in range(3):
        result[i,1+j]=pos[i][j];result[i,5+j]=force[j]


class GroundReactionRecorder:
    def __init__(self):
        self.buffer=None;self.frames=[];self.points=[];self.velocity=[];self.offsets=[0]
    def capture(self,k,meter):
        if k<300:return
        assert meter.worlds==1
        if self.buffer is None:self.buffer=wp.zeros((meter.capacity,8),dtype=float,device=meter.device)
        d=meter.sim.wp_data;c=d.contact
        wp.launch(world_forces,dim=meter.capacity,inputs=[meter.sim.wp_model.opt.cone,meter.floor,d.nacon,c.geom,c.worldid,
            meter.kinds,c.pos,c.frame,c.friction,c.dim,c.efc_address,d.efc.force,d.njmax,self.buffer],device=meter.device)
        values=wp.to_torch(self.buffer);active=values[values[:,0]>=0].cpu().numpy().copy()
        active[:,4:]/=meter.weight
        np.testing.assert_allclose(active[:,7],active[:,4],atol=3e-6,rtol=3e-6)
        measured=(wp.to_torch(meter.normal)[0]/meter.weight).cpu().numpy()
        normal=active[:,4]
        sums=[sum(normal)]+[sum(normal[active[:,0]==kind]) for kind in (1,2,3)]
        np.testing.assert_allclose(sums,measured,atol=4e-6,rtol=4e-6)
        self.frames.append(k);self.points.append(active);self.offsets.append(self.offsets[-1]+len(active))
        self.velocity.append(meter.sim.data.qvel[0].cpu().numpy().copy())
    def save(self,path):
        np.savez_compressed(path,control=self.frames,offsets=self.offsets,points=np.concatenate(self.points),qvel=self.velocity)
