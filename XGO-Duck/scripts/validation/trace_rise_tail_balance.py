"""Replay the saved planning inputs, separating geometric, equilibrium and torque checks."""
from pathlib import Path
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from unittest.mock import patch
import numpy as np
import mujoco
import plan_measured_getup_path as live
import plan_getup_training_rearward as rear

config=Path('configs/experiments')
source=Path('records/evaluations/accepted-route-nominal')
out=source.with_name('rise-tail-balance')
spec=json.loads((config/'rise_tail_balance.json').read_bytes())
cfg=json.loads((config/'accepted_route_nominal.json').read_bytes())


def solve(case):
    role,world=case
    stem=role+'-'+str(world)
    folder=source/role/'pivot-journal'
    target=next(r for r in json.loads((folder/'measured-selection.json').read_bytes()) if r['world']==world)
    model=mujoco.MjModel.from_binary_path(str(folder/'native-planner.mjb'))
    with np.load(folder/'measured-entry.npz') as z:
        i=np.flatnonzero(z['worlds']==world).item()
        args=z['qpos'][i],z['loads'][i],int(z['mode'][i])

    def capture(model,data,neck,addr,names,head_floor=None):
        assert head_floor==0.
        tail,rows=rear.plan(model,data,neck,addr,names,head_floor=head_floor)
        np.savez_compressed(out/(stem+'.npz'),neck=neck,tail=tail,addr=addr)
        return tail,rows

    real=rear.balance
    loads=[]
    def trace(*args):
        result=real(*args)
        loads.append(result)
        return result

    with patch.object(live,'plan_rearward',capture), patch.object(rear,'balance',trace):
        path,report=live.plan(model,cfg,*args)
    for k,v in report.items():
        if isinstance(v,str):assert target[k]==v
        else:np.testing.assert_allclose(v,target[k],atol=1e-8,rtol=0)
    assert (path is not None)==('path_sha256' in target)
    if path is not None:
        with np.load(folder/f'measured-path-{world}.npz') as z:
            np.testing.assert_allclose(z['planned_qpos'],path,rtol=0,atol=1e-7)
    with np.load(out/(stem+'.npz')) as z:
        tail=z['tail']
    data=mujoco.MjData(model)
    assert len(loads)==len(tail)
    rows=[dict(role=role,world=world,control=375+i,**rear.inspect(model,data,q),**load)
          for i,(q,load) in enumerate(zip(tail,loads))]
    assert sum(r['support_ok']*r['feasible'] for r in rows)==report['static_and_supported_tail']
    print(stem,len(rows),'geometry',sum(r['support_ok'] for r in rows),'LP',sum(r['peak_fraction'] is not None for r in rows),
          'static',sum(r['feasible'] for r in rows),'minimum margin',min(r['margin_mm'] for r in rows if r['margin_mm'] is not None),flush=True)
    with (out/(stem+'.csv')).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    for f,digest in spec['source'].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest,f
    with ProcessPoolExecutor(6,mp_context=get_context('fork')) as pool:
        list(pool.map(solve,spec['cases']))
