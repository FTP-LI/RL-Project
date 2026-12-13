"""One ordering rule for both the position refresh and the integrating solve.
Compared to the earlier sorted diagnostic, only the end-of-control refresh is new.
Capture is process-local. Keep the original integrator, collision test, actuator and guard.
"""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import numpy as np
import warp as wp
import mujoco_warp as mw
from analyze_walk_speed_tracking import ROOT,read,dump,digest
from candidate_roll_solver_77 import canonical,adjust as sorted_steps
@contextmanager
def adjust(env,folder):
    spec=read(ROOT/"configs/experiments/roll_boundary_77_candidate.json")
    assert spec["code"]==digest(Path(__file__))
    assert spec["prior"]==digest(Path(__file__).with_name("candidate_roll_solver_77.py"))
    assert spec["evidence"]==digest(ROOT/"records/reports/roll-boundary-77/probe.csv")
    sim=env.sim;m=sim.wp_model;d=sim.wp_data
    assert not m.is_sparse and int(m.opt.cone)==0 and sim.use_cuda_graph
    with sorted_steps(env,folder),wp.ScopedDevice(sim.wp_device):
        launch=wp.launch
        begin=wp.empty_like(d.nefc);bad=wp.zeros_like(d.nefc)
        hits=[]
        def inject(*args,**kw):
            out=kw.get("outputs") or []
            init=len(out)==6 and out[0] is d.nefc and out[1] is d.contact.efc_address and out[2] is d.efc.id
            if init:wp.copy(begin,d.nefc)
            result=launch(*args,**kw)
            if init:
                hits.append(1)
                launch(canonical,dim=d.nworld,inputs=[begin,d.nefc,d.efc.id,d.contact.efc_address,
                    d.contact.geom,d.contact.pos,d.contact.worldid,d.contact.dim,bad,d.njmax])
            return result
        with patch.object(wp,"launch",inject),wp.ScopedCapture() as graph:
            mw.forward(m,d)
        assert hits==[1]
        old=sim.forward_graph
        # observe_forward was bound at runner creation. Intercept env.step itself
        # so only the end-of-control forward invocation sees this graph.
        original=env.step
        count=[0]
        def advance(*args,**kwargs):
            k=env.common_step_counter
            if 600<=k<660:
                with patch.object(sim,"forward_graph",graph.graph):
                    result=original(*args,**kwargs)
                count[0]+=1
                if k in (600,601,659):
                    assert not np.any(bad.numpy())
                    print("REFRESH",k+1,count[0],flush=True)
                    dump(folder/"refresh.json",dict(solves=count[0],faults=0,original_graph=sim.forward_graph is old))
                return result
            return original(*args,**kwargs)
        with patch.object(env,"step",advance):yield
        assert count==[60] and not np.any(bad.numpy()) and sim.forward_graph is old
