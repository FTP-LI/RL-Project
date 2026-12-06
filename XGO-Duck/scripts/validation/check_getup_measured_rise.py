"""Test a fixed-sole rise from measured crouches at the stand handback, with both contacts observed."""
import json
import mujoco
import numpy as np
from mjlab.scene import Scene
from check_getup_planted_shift import ROOT,configured,checked,save
from check_getup_supported_rise import rise


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_planted_pivot']
    src=checked(ROOT/node['collection'],node['collection_sha256']);folder=src.parent
    cfg=json.loads((folder/'protocol.json').read_bytes());raw=json.loads(src.read_bytes())
    branch=raw['branches']['release-command']
    selected=json.loads(checked(folder/'pivot-control.json',raw['pivot_dose_sha256']).read_bytes())
    model=Scene(configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    c=cfg['environment']['criteria'];plan=cfg['left_hip']['pivot']
    out=ROOT/'records/reports/getup-pivot-stand-entry';rows=[];reports=[]
    for sel in selected['selection']:
        if not sel['eligible']:continue
        w=sel['scene'];k=plan['control']+sel['duration_controls']+plan['hold_controls']
        part=next(p for p in branch['chunks'] if p['first']<=k<=p['last'])
        with np.load(checked(folder/'release-command'/part['file'],part['sha256'])) as z:
            j=k-part['first'];ref=z['qpos'][j,w].astype(float)
            assert z['original_feet'][j,w].all() and z['head_contact'][j,w]
        poses,waypoints=rise(model,data,ref,raw['qpos_joint_addresses'],c['nominal_height_m'])
        rows.extend(dict(scene=w,control=k,**r) for r in waypoints)
        end=waypoints[-1];drift=max(r['foot_drift_mm'] for r in waypoints);margin=min(r['margin_mm'] for r in waypoints)
        okay=(abs(end['height_m']-c['nominal_height_m'])<=c['height_tolerance_m'] and end['tilt_deg']<=c['tilt_max_deg']
            and drift<=.5 and margin>=5 and end['head_clearance_mm']>=5)
        reports.append(dict(scene=w,source=src.parent.name,control=k,initial_height_mm=ref[2]*1000,
            final_height_mm=end['height_m']*1000,head_clearance_mm=end['head_clearance_mm'],min_margin_mm=margin,
            max_foot_drift_mm=drift,final_margin_mm=end['margin_mm'],geometry_pass=int(okay)))
    save(out,'measured-rise-waypoints.csv',rows);save(out,'measured-rise.csv',reports);print(reports)


if __name__=='__main__':main()
