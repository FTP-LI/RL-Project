"""Test a stricter terminal trunk angle at fixed height and unchanged foot poses."""
from contextlib import contextmanager,nullcontext
from unittest.mock import patch
import json
import numpy as np
import mujoco
from screen_getup_terminal_height_reserve import ROOT,checked,write_rows,keep_support,finish,SelfContact,geometry,inspect,balance,retime


@contextmanager
def limit_trunk_angle(model,data,maximum_deg):
    solve=finish.least_squares
    def wrapped(fun,x0,**kwargs):
        def residual(x):
            old=fun(x);q=data.qpos
            tilt=np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1))
            return np.r_[old,max(0.,tilt-np.deg2rad(maximum_deg))/.003]
        return solve(residual,x0,**kwargs)
    with patch.object(finish,'least_squares',wrapped):yield


def main():
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_planted_ankle_feedback']
    src=checked(ROOT/n['collection'],n['collection_sha256']);col=json.loads(src.read_bytes())
    cfg=json.loads(checked(ROOT/n['protocol'],col['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    data=mujoco.MjData(model);rows=[]
    for w in (223,428):
        with np.load(src.parent/'open-loop-first/pivot-journal'/f'supported-rise-{w}.npz') as z:q=z['planned_qpos']
        start=q[-1];guard=SelfContact(model,data,q[0])
        for limit in (13.5,8.):
            with keep_support(finish,model,data,guard),limit_trunk_angle(model,data,limit) if limit==8 else nullcontext():
                tail=finish.extend(model,data,start,start[2]-.003)
            chain,_=retime(np.vstack([start,tail]))
            for i,pose in enumerate(chain):
                obs=inspect(model,data,pose);forces=balance(model,data,pose,.8)
                rows.append(dict(world=w,terminal_limit_deg=limit,offset=i,last=len(chain)-1,
                    feasible=forces['feasible'],peak_fraction=forces['peak_fraction'],**obs))
            print(w,limit,rows[-1]['height_mm'],rows[-1]['tilt_deg'],rows[-1]['margin_mm'],rows[-1]['feasible'],flush=True)
    out=ROOT/'records/reports/getup-terminal-tilt';out.mkdir(exist_ok=True)
    write_rows(out/'planned-poses.csv',rows)
if __name__=='__main__':main()
