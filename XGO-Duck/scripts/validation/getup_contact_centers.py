"""Measure floor-normal center of pressure of the head and each foot after the solver."""
import warp as wp
from getup_support_credit_device import contact_force_fn, vec5


@wp.kernel
def accumulate(cone:int, floor:int, wanted0:int, wanted1:int, count:wp.array[int],
               pairs:wp.array[wp.vec2i], worlds:wp.array[int], kinds:wp.array[int],
               pos:wp.array[wp.vec3], frame:wp.array[wp.mat33], friction:wp.array[vec5],
               dim:wp.array[int], address:wp.array2d[int], force:wp.array2d[float], njmax:int,
               sums:wp.array3d[float]):
    i=wp.tid()
    if i>=count[0]:return
    w=worlds[i]
    if w!=wanted0 and w!=wanted1:return
    pair=pairs[i]
    if (pair[0]==floor)==(pair[1]==floor):return
    geom=pair[1] if pair[0]==floor else pair[0]
    kind=kinds[geom]
    if kind<=0:return
    value=contact_force_fn(cone,frame,friction,dim,address,force,njmax,count,w,i,False)
    normal=wp.max(value[0],0.)
    row=int(w==wanted1)
    wp.atomic_add(sums,row,kind-1,0,normal)
    wp.atomic_add(sums,row,kind-1,1,normal*pos[i][0])
    wp.atomic_add(sums,row,kind-1,2,normal*pos[i][1])


def centers(meter, worlds, buffer):
    data=meter.sim.wp_data;model=meter.sim.wp_model;c=data.contact
    buffer.zero_()
    wp.launch(accumulate,dim=meter.capacity,inputs=[model.opt.cone,meter.floor,*worlds,data.nacon,
        c.geom,c.worldid,meter.kinds,c.pos,c.frame,c.friction,c.dim,c.efc_address,data.efc.force,
        data.njmax,buffer],device=meter.device)
    return wp.to_torch(buffer)
