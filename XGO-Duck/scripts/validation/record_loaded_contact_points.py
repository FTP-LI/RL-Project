"""Log native per-point floor normal loads alongside the existing independently accumulated foot totals."""
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn,vec5


@wp.kernel
def read_points(cone:int,floor:int,count:wp.array[int],pairs:wp.array[wp.vec2i],worlds:wp.array[int],
                kinds:wp.array[int],pos:wp.array[wp.vec3],frame:wp.array[wp.mat33],friction:wp.array[vec5],
                dim:wp.array[int],addresses:wp.array2d[int],forces:wp.array2d[float],njmax:int,result:wp.array2d[float]):
    i=wp.tid()
    result[i,0]=0.
    if i>=count[0]:return
    pair=pairs[i]
    if (pair[0]==floor)==(pair[1]==floor):return
    other=pair[0]
    if other==floor:other=pair[1]
    kind=kinds[other]
    if kind!=2 and kind!=3:return
    wrench=contact_force_fn(cone,frame,friction,dim,addresses,forces,njmax,count,worlds[i],i,False)
    if wrench[0]<=0.:return
    result[i,0]=float(kind)
    for axis in range(3):result[i,1+axis]=pos[i][axis]
    result[i,4]=wrench[0]


class PointRecorder:
    def __init__(self):
        self.buffer=None;self.frames=[];self.points=[];self.starts=[0]

    def capture(self,k,meter):
        if k<300:return
        assert meter.worlds==1
        if self.buffer is None:self.buffer=wp.zeros((meter.capacity,5),dtype=float,device=meter.device)
        data=meter.sim.wp_data;c=data.contact
        wp.launch(read_points,dim=meter.capacity,inputs=[meter.sim.wp_model.opt.cone,meter.floor,data.nacon,c.geom,
            c.worldid,meter.kinds,c.pos,c.frame,c.friction,c.dim,c.efc_address,data.efc.force,data.njmax,self.buffer],device=meter.device)
        values=wp.to_torch(self.buffer)
        active=values[values[:,0]>0].cpu().numpy().copy()
        active[:,4]/=meter.weight
        actual=(wp.to_torch(meter.normal)[0,2:4]/meter.weight).cpu().numpy()
        totals=[sum(active[active[:,0]==kind,4]) for kind in (2,3)]
        np.testing.assert_allclose(totals,actual,atol=3e-6,rtol=3e-6)
        self.frames.append(k);self.points.append(active);self.starts.append(self.starts[-1]+len(active))

    def save(self,path):
        np.savez_compressed(path,control=np.asarray(self.frames),offsets=np.asarray(self.starts),points=np.concatenate(self.points))
