"""Compare zero- and eight-millimetre terminal height extensions on the same completed rise."""
import csv
import json
import numpy as np
import mujoco
from check_getup_neck_target_handoff import ROOT,checked,write_rows
from check_getup_waypoint_segments import inspect,retime
from check_getup_stance_torque import balance
from plan_getup_collision_aware import SelfContact,geometry
from screen_getup_head_release_balance import keep_support,finish

def main():
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_head_release_balance_physical']
    f=checked(ROOT/n['collection'],n['collection_sha256'])
    col=json.loads(f.read_bytes());cfg=json.loads(checked(ROOT/n['protocol'],col['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    data=mujoco.MjData(model);rows=[]
    for w in (223,428):
        with np.load(f.parent/'support-before-lift/pivot-journal'/f'supported-rise-{w}.npz') as z:path=z['planned_qpos']
        guard=SelfContact(model,data,path[0]);start=path[-1]
        for extra_mm in (0,8):
            # extend() adds 3 mm to its lower argument. Set the intended final height explicitly.
            with keep_support(finish,model,data,guard):
                tail=finish.extend(model,data,start,start[2]-.003+extra_mm*.001)
            tail,_=retime(np.vstack([start,tail]))
            for k,q in enumerate(tail):
                pose=inspect(model,data,q);support=balance(model,data,q,.8)
                rows.append(dict(world=w,increase_mm=extra_mm,offset=k,last=len(tail)-1,
                    cumulative_controls=len(path)-1+k,feet_only_balance=support['feasible'],
                    motor_fraction=support['peak_fraction'],max_self_mm=1000*guard.depths().max(),**pose))
            print(rows[-1],flush=True)
    out=ROOT/'records/reports/getup-terminal-height-reserve';out.mkdir(exist_ok=True)
    write_rows(out/'planned-extension.csv',rows)

if __name__=='__main__':main()
