"""Record individual solved floor contacts at 2ms for the four paired worlds."""
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn, vec5

WORLDS=[297,798,677,344]
@wp.kernel
def capture(cone:int, floor:int, nr:wp.array[int], pair:wp.array[wp.vec2i], wid:wp.array[int],
            group:wp.array[int], selected:wp.array[int], frames:wp.array[wp.mat33], pos:wp.array[wp.vec3],
            mu:wp.array[vec5], dim:wp.array[int], addr:wp.array2d[int], efc:wp.array2d[float], nj:int,
            counts:wp.array[int], fields:wp.array3d[float]):
    s=wp.tid()
    if s>=nr[0]:return
    w=wid[s]; i=selected[w]
    if i<0:return
    a=pair[s][0];b=pair[s][1]
    if (a==floor)==(b==floor):return
    g=b;sign=float(1.0)
    if a!=floor:
        g=a;sign=-1.0
    if group[g]<0:return
    v=contact_force_fn(cone,frames,mu,dim,addr,efc,nj,nr,w,s,True)
    if sign*v[2]<=0.0:return
    k=wp.atomic_add(counts,i,1)
    if k>=fields.shape[1]:return
    fields[i,k,0]=float(group[g])
    for j in range(3):
        fields[i,k,1+j]=pos[s][j]
        fields[i,k,4+j]=sign*v[j];fields[i,k,7+j]=sign*v[3+j]

def hook(env,folder,storage,window=(100,113)):
    ids=torch.tensor(WORLDS,device=env.device)
    lookup=np.full(env.num_envs,-1,dtype=np.int32);lookup[WORLDS]=np.arange(4)
    selected=wp.array(lookup,dtype=int,device=env.sim.wp_device)
    trunk=env.sim.mj_model.body('robot/trunk_base').id
    def sample(role,k,meter,dt):
        if not window[0]<=k<window[1]:return
        d=env.sim.wp_data;c=d.contact
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
            counts=wp.zeros(4,dtype=int,device=meter.device)
            fields=wp.zeros((4,64,10),dtype=float,device=meter.device)
            wp.launch(capture,dim=meter.capacity,inputs=[env.sim.wp_model.opt.cone,meter.floor,d.nacon,c.geom,c.worldid,meter.kinds,selected,c.frame,c.pos,c.friction,c.dim,c.efc_address,d.efc.force,d.njmax,counts,fields],device=meter.device)
            storage.setdefault(role,[]).append((k,wp.to_torch(counts),wp.to_torch(fields),wp.to_torch(d.subtree_com)[ids,trunk].clone(),wp.to_torch(d.xmat)[ids,trunk].clone(),wp.to_torch(meter.normal)[ids].clone()))
    return sample

def save(folder,storage,ledger,window=(100,113)):
    for role,rows in storage.items():
        k,counts,entries,com,rot,normal=zip(*rows)
        data={key:torch.stack(val).cpu().numpy() for key,val in zip(('count','contacts','com','rot','normal_n'),(counts,entries,com,rot,normal))}
        assert data['count'].max()<=64 and np.isfinite(data['contacts']).all()
        np.testing.assert_array_equal(k,np.repeat(np.arange(*window),10))
        path=folder/role/'solved-wrench.npz'
        np.savez_compressed(path,control=k,worlds=WORLDS,**data)
        from analyze_getup_release_turn import sha
        ledger['branches'][role]['wrench_sha256']=sha(path)

