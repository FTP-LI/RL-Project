"""Within a single restored-snapshot evaluation, memoize only the CPU geometry solve.

Contact loads, support eligibility, GPU state and actual commands are always recomputed.
The solver overwrites data.qpos and runs mj_forward on every evaluation. Its caller
uses only the returned geometry, never the scratch MjData at the end of the solve.
"""
import copy
from time import perf_counter
import numpy as np


class RepeatedGeometry:
    def __init__(self, solve):
        self.solve=solve
        self.model=None
        self.results={}
        self.hits=0
        self.misses=0
        self.elapsed=0.

    def __call__(self,model,data,ref,addresses,normal_local,**options):
        if self.model is None:
            self.model=model
        assert model is self.model
        def identity(x):
            a=np.asarray(x)
            return (a.dtype.str,a.shape,a.tobytes())
        key=(identity(ref),identity(addresses),identity(normal_local),tuple(sorted(options.items())))
        if key in self.results:
            self.hits+=1
            return copy.deepcopy(self.results[key])
        start=perf_counter()
        value=self.solve(model,data,ref,addresses,normal_local,**options)
        self.elapsed+=perf_counter()-start
        self.results[key]=copy.deepcopy(value)
        self.misses+=1
        return value


def audit(stage):
    from pathlib import Path
    import json
    from check_getup_early_blend_timing import ROOT,checked
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    archive=checked(ROOT/node["collection"],node["collection_sha256"])
    meta=json.loads(archive.read_bytes())
    first=None
    rows=[]
    for role,branch in meta["branches"].items():
        folder=archive.parent/role/"pivot-journal"
        selection=json.loads(checked(folder/"pivot-control.json",branch["pivot_sha256"]).read_bytes())["selection"]
        loads=[row.pop("head_left_right_bw") for row in selection]
        paths={}
        for row in selection:
            if row["eligible"]:
                with np.load(folder/("pivot-path-%d.npz"%row["scene"])) as z:
                    paths[row["scene"]]=z["physical_qpos"]
        if first is None:
            first=selection,loads,paths
        assert first[0]==selection and first[2].keys()==paths.keys()
        for w,q in paths.items():
            np.testing.assert_array_equal(first[2][w],q)
        rows.append(dict(role=role,solves=len(selection),identical_geometry=len(selection),
                         identical_paths=sorted(paths),changed_load_rows=sum(a!=b for a,b in zip(first[1],loads))))
    print(rows)
    return rows


if __name__=="__main__":
    import sys
    print(audit(sys.argv[1])[-1])
