"""Measure the received neck goal, joint angle, head contact and solved foot loads on matching frames."""
import csv
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows


def main():
    key='getup_supported_neck_return'
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    file=checked(ROOT/n['collection'],n['collection_sha256'])
    col=json.loads(file.read_bytes());cfg=json.loads(checked(ROOT/n['protocol'],n['protocol_sha256']).read_bytes())
    roles=cfg['standing_pair']['roles'][1:]
    adj=json.loads(checked(file.parent/'settled-leg-adjustment.json',col['adjustment_sha256']).read_bytes())
    loads={(r['role'],r['world'],r['control']):r['foot_load_bw'] for r in adj}
    ix=cfg['walking']['joint_names'].index('neck_pitch');addr=col['qpos_joint_addresses'][ix]
    rows=[];summary=[]
    for role in roles:
        branch=col['branches'][role];folder=file.parent/role;frames={}
        for part in branch['chunks']:
            low=max(400,part['first']);high=min(550,part['last'])
            if high<low:continue
            with np.load(checked(folder/part['file'],part['sha256'])) as z:
                for t in range(low,high+1):
                    i=t-part['first']
                    # Slice each array once below instead of decompressing once per scene.
                    if t==low:
                        s=slice(low-part['first'],high-part['first']+1)
                        qq=z['qpos'][s];head=z['head_contact'][s];feet=z['original_feet'][s]
                    frames[t]=(qq[t-low],head[t-low],feet[t-low])
        if role==roles[0]:common=frames[400]
        frames[400]=common
        with np.load(checked(folder/'pre-roll-standing.npz',branch['standing_sha256'])) as z:
            targets=z['actual_target'][300:450,:,ix]
        for w in sorted({r['world'] for r in adj if r['role']==role}):
            segment=[]
            for k in range(400,550):
                before,head,feet=frames[k];after=frames[k+1][0];load=loads[role,w,k]
                row=dict(role=role,world=w,control=k,elapsed_ms=20*(k-400),before_rad=before[w,addr],
                    sent_rad=targets[k-400,w],after_rad=after[w,addr],head_before=int(head[w]),
                    left_contact=int(feet[w,0]),right_contact=int(feet[w,1]),left_load_bw=load[0],right_load_bw=load[1])
                segment.append(row)
            rows.extend(segment)
            summary.append(dict(role=role,world=w,initial_rad=segment[0]['before_rad'],final_rad=segment[-1]['after_rad'],
                final_sent_rad=segment[-1]['sent_rad'],both_load_and_head_free_samples=sum(
                    r['head_before']==0 and min(r['left_load_bw'],r['right_load_bw'])>=.01 for r in segment),
                samples=len(segment)))
    out=ROOT/'records/reports/getup-supported-neck-return'
    write_rows(out/'neck-response.csv',rows);write_rows(out/'neck-response-summary.csv',summary)
if __name__=='__main__':main()
