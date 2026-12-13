"""One factor: order dense contact blocks before building the Jacobian, only for rolling.
No solver settings, policy inputs, forces, contacts or admission rules are replaced.
"""
from contextlib import contextmanager
from unittest.mock import patch
import warp as wp
import mujoco_warp as mw
from analyze_walk_speed_tracking import ROOT,read,dump,digest
import numpy as np

@wp.func
def earlier(a:int,b:int,geo:wp.array(dtype=wp.vec2i),pos:wp.array(dtype=wp.vec3)):
    if geo[a][0]!=geo[b][0]:
        return geo[a][0]<geo[b][0]
    if geo[a][1]!=geo[b][1]:
        return geo[a][1]<geo[b][1]
    if pos[a][0]!=pos[b][0]:
        return pos[a][0]<pos[b][0]
    if pos[a][1]!=pos[b][1]:
        return pos[a][1]<pos[b][1]
    return pos[a][2]<pos[b][2]

@wp.kernel(enable_backward=False)
def canonical(begin:wp.array(dtype=int),end:wp.array(dtype=int),ids:wp.array2d(dtype=int),
              addr:wp.array2d(dtype=int),geo:wp.array(dtype=wp.vec2i),pos:wp.array(dtype=wp.vec3),
              world:wp.array(dtype=int),dim:wp.array(dtype=int),fault:wp.array(dtype=int),limit:int):
    w=wp.tid()
    lo=begin[w]
    hi=end[w]
    if hi>limit or hi<lo:
        fault[w]=1
        return
    # Dense pyramid: these are still only contact IDs and row pointers.
    # Each thread owns an entire world. Keep the original order within a block.
    i=int(lo)
    while i<hi:
        a=ids[w,i]
        if world[a]!=w or addr[a,0]!=i:
            fault[w]=2
            return
        size=wp.max(1,2*(dim[a]-1))
        if i+size>hi:
            fault[w]=3
            return
        j=int(i)
        while j>lo:
            b=ids[w,j-1]
            if not earlier(a,b,geo,pos):
                break
            ids[w,j-1+size]=b
            j-=1
        for k in range(size):
            ids[w,j+k]=a
        i+=size
    i=int(lo)
    while i<hi:
        a=ids[w,i]
        size=wp.max(1,2*(dim[a]-1))
        for k in range(size):
            if i+k>=hi or ids[w,i+k]!=a:
                fault[w]=4
                return
            addr[a,k]=i+k
        i+=size

@contextmanager
def adjust(env,folder):
    import pathlib
    spec=read(ROOT/"configs/experiments/roll_solver_77_candidate.json")
    assert digest(pathlib.Path(__file__))==spec["code"]
    assert digest(ROOT/"records/reports/roll-solver-77/original.json")==spec["evidence"]
    sim=env.sim;m=sim.wp_model;d=sim.wp_data
    assert not m.is_sparse and int(m.opt.cone)==0 and sim.use_cuda_graph
    default=sim.step_graph
    launch=wp.launch
    hits=[]
    with wp.ScopedDevice(sim.wp_device):
        begin=wp.empty_like(d.nefc)
        fault=wp.zeros_like(d.nefc)
        wp.load_module(module=__name__,device=sim.wp_device)
        def inject(*args,**kw):
            outputs=kw.get("outputs") or []
            init=len(outputs)==6 and outputs[0] is d.nefc and outputs[1] is d.contact.efc_address and outputs[2] is d.efc.id
            if init:wp.copy(begin,d.nefc)
            result=launch(*args,**kw)
            if init:
                hits.append(1)
                launch(canonical,dim=d.nworld,inputs=[begin,d.nefc,d.efc.id,d.contact.efc_address,
                    d.contact.geom,d.contact.pos,d.contact.worldid,d.contact.dim,fault,d.njmax])
            return result
        with patch.object(wp,"launch",inject),wp.ScopedCapture() as captured:
            mw.step(m,d)
        assert hits==[1],hits
        count=[0]
        step=sim.step
        def solve():
            if count[0]<1200:
                with patch.object(sim,"step_graph",captured.graph):
                    step()  # keep mjlab NaN guard and stream handling
                count[0]+=1
                if count[0] in (1,20,920,1200):
                    assert not np.any(fault.numpy()),"contact permutation failed"
                    print("CANONICAL",count[0],flush=True)
            else:step()
        # SolverClock saves this callable before the outer 4ms clock is installed.
        with patch.object(sim,"step",solve):
            yield
        assert count[0]==1200 and not np.any(fault.numpy()) and sim.step_graph is default
        dump(folder/"permutation.json",dict(solves=count[0],worlds=d.nworld,faults=0,original_graph=True))
