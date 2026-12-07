"""Compare control delivery, ankle motion, forward foot margin and foot loading on the same clock."""
import csv
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows


def first_run(mask,count=3):
    for i in range(len(mask)-count+1):
        if all(mask[i:i+count]):return 400+i
    return None


def main(key='getup_forward_support'):
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    f=checked(ROOT/node['collection'],node['collection_sha256']);c=json.loads(f.read_bytes())
    cfg=json.loads(checked(ROOT/node['protocol'],node['protocol_sha256']).read_bytes())
    roles=cfg['standing_pair']['roles'][1:];out=ROOT/'records/reports'/key.replace('_','-')
    data=json.loads(checked(f.parent/'settled-leg-adjustment.json',c['adjustment_sha256']).read_bytes())
    samples={(r['role'],r['world'],r['control']):r for r in data if r['control']>=400}
    worlds=sorted({w for _,w,_ in samples})
    axes=[cfg['walking']['joint_names'].index(side+'_ankle') for side in ('left','right')]
    addr=np.asarray(c['qpos_joint_addresses'])[axes]
    rows=[];summary=[]
    for role in roles:
        b=c['branches'][role];q={}
        for part in b['chunks']:
            lo=max(part['first'],400);hi=min(part['last'],550)
            if lo>hi:continue
            with np.load(checked(f.parent/role/part['file'],part['sha256'])) as z:
                sl=slice(lo-part['first'],hi-part['first']+1)
                q.update(zip(range(lo,hi+1),z['qpos'][sl,worlds][:,:,addr]))
        if role==roles[0]:common=q[400]
        q[400]=common
        with np.load(checked(f.parent/role/'pre-roll-standing.npz',b['standing_sha256'])) as z:
            sent=z['actual_target'][300:450,worlds][:,:,axes]
        for i,w in enumerate(worlds):
            series=[]
            for k in range(400,550):
                rec=samples[role,w,k];br=rec['braking'];left,right=rec['foot_load_bw']
                row=dict(role=role,world=w,control=k,elapsed_ms=(k-400)*20,
                    forward_margin_mm=None if br['margin_m'] is None else 1000*br['margin_m'],
                    forward_speed_m_s=br['forward_speed_m_s'],left_load_bw=left,right_load_bw=right,
                    left_offset_rad=br['delivered_rad'][0],right_offset_rad=br['delivered_rad'][1],
                    left_sent_rad=sent[k-400,i,0],right_sent_rad=sent[k-400,i,1],
                    left_measured_rad=q[k][i,0],right_measured_rad=q[k][i,1])
                series.append(row)
            rows.extend(series)
            cross=first_run([r['forward_margin_mm'] is not None and r['forward_margin_mm']<0 for r in series])
            unload=first_run([min(r['left_load_bw'],r['right_load_bw'])<.01 for r in series])
            dose=first_run([max(abs(r['left_offset_rad']),abs(r['right_offset_rad']))>3e-5 for r in series],1)
            summary.append(dict(role=role,world=w,first_delivered=dose,first_3_outside=cross,first_3_unloaded=unload,
                 both_loaded_samples=sum(min(r['left_load_bw'],r['right_load_bw'])>=.01 for r in series),samples=len(series)))
    write_rows(out/'braking-traces.csv',rows);write_rows(out/'braking-events.csv',summary)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',nargs='?',default='getup_forward_support');main(parser.parse_args().stage)
