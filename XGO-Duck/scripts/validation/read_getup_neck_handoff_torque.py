"""Read measured motor and ground force from the earlier native four-millisecond pressure recordings."""
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_pivot_pressure_response']
    collection=checked(ROOT/node['collection'],node['collection_sha256'])
    meta=json.loads(collection.read_bytes())
    protocol=checked(ROOT/node['protocol'],meta['protocol_sha256'])
    cfg=json.loads(protocol.read_bytes())
    rows=[]
    with np.load(checked(collection.parent/'pivot-pressure.npz',meta['entry_response_sha256'])) as z:
        n=z['joint_names'].tolist().index('neck_pitch')
        for i,k in enumerate(z['control']):
            if not 175<=k<=206:continue
            for j,w in enumerate(z['worlds']):
                rows.append(dict(role=z['role'][i],world=w,control=k,sim_time=float(z['time'][i,j]),
                    requested_neck_rad=float(z['target'][i,j,n]),neck_lower_rad=cfg['walking']['joint_limits'][n][0],
                    neck_actual_rad=float(z['qpos'][i,j,7+n]),neck_speed_rad_s=float(z['qvel'][i,j,6+n]),
                    actuator_torque_nm=float(z['torque'][i,j,n]),head_load_bw=float(z['load_bw'][i,j,1])))
    out=ROOT/'records/reports/getup-neck-target-handoff'
    out.mkdir(exist_ok=True);write_rows(out/'earlier-physical-torque.csv',rows)
    for role in ('selected-first','selected-repeat'):
        for world in (223,428):
            first=next(r for r in rows if r['role']==role and r['world']==world)
            print(first)

if __name__=='__main__':main()
