"""Look forward from each failed scene's last matched successful donor before control 175."""
import csv
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows
from find_getup_physical_demonstrations import gravity_body

def main():
    out=ROOT/'records/reports/getup-demonstration-coverage'
    with (out/'coverage-before-step175.csv').open() as f:
        pairs={int(r['query']):r for r in csv.DictReader(f) if r['complete']=='0' and r['representative']}
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_self_contact_physical']
    src=checked(ROOT/node['collection'],node['collection_sha256'])
    col=json.loads(src.read_bytes());role='selected-first';branch=col['branches'][role];folder=src.parent/role
    cfg=json.loads(checked(ROOT/node['protocol'],col['protocol_sha256']).read_bytes())
    labels=cfg['walking']['joint_names']
    with np.load(checked(folder/'pre-roll-standing.npz',branch['standing_sha256'])) as z:targets=z['actual_target']
    chunk=branch['chunks'][0]
    with np.load(checked(folder/chunk['file'],chunk['sha256'])) as z:
        q=z['qpos'];feet=z['original_feet'];head=z['head_contact'];clock=z['control']
    np.testing.assert_array_equal(clock,np.arange(101,201))
    rows=[]
    for w,p in pairs.items():
        donor=int(p['representative']);k=int(p['control']);d=int(p['representative_state'])
        for j in range(21):
            iq,id_=k+j-101,d+j-101
            own,peer=(targets[k+j-100,w],targets[d+j-100,donor])
            own_delta=own-targets[k-101,w];peer_delta=peer-targets[d-101,donor]
            change=peer_delta-own_delta
            idx=int(np.argmax(abs(change)))
            a,b=gravity_body(q[iq,w]),gravity_body(q[id_,donor])
            rows.append(dict(world=w,donor=donor,query_state=k+j,donor_state=d+j,elapsed_ms=20*j,
                target_rms_rad=float(np.sqrt(np.mean((peer-own)**2))),relative_target_rms_rad=float(np.sqrt(np.mean(change**2))),
                largest_relative_joint=labels[idx],largest_relative_difference_rad=change[idx],
                actual_joint_rms_rad=np.sqrt(np.mean((q[iq,w,7:]-q[id_,donor,7:])**2)),
                gravity_difference_deg=np.degrees(np.arccos(np.clip(a@b,-1,1))),
                failed_head=int(head[iq,w]),donor_head=int(head[id_,donor]),
                failed_left=int(feet[iq,w,0]),donor_left=int(feet[id_,donor,0]),
                failed_right=int(feet[iq,w,1]),donor_right=int(feet[id_,donor,1])))
    write_rows(out/'matched-target-sequences.csv',rows)
    for row in rows:
        if row['elapsed_ms'] in (0,100):print(row['world'],row['query_state'],row['donor'],row['elapsed_ms'],row['largest_relative_joint'],round(row['largest_relative_difference_rad'],3),round(row['gravity_difference_deg'],1))
if __name__=='__main__':main()
