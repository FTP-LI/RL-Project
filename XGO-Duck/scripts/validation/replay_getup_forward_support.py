"""Replay the new correction on saved states before running contact dynamics with it enabled."""
import json
import numpy as np
from screen_getup_terminal_height_reserve import ROOT,checked,geometry,write_rows
from getup_forward_support_feedback import ForwardSupportFeedback


def main():
    key='getup_supported_neck_return';n=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    f=checked(ROOT/n['collection'],n['collection_sha256']);col=json.loads(f.read_bytes())
    cfg=json.loads(checked(ROOT/n['protocol'],n['protocol_sha256']).read_bytes());roles=cfg['standing_pair']['roles']
    role=roles[-1];ref=roles[1];loads=json.loads(checked(f.parent/'settled-leg-adjustment.json',col['adjustment_sha256']).read_bytes())
    by={(r['world'],r['control']):r['foot_load_bw'] for r in loads if r['role']==role}
    worlds=sorted({w for w,k in by if k==400})
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    law=ForwardSupportFeedback(model,col['qpos_joint_addresses'],cfg['walking']['joint_names'])
    rows=[]
    for owner,low,high in ((ref,400,400),(role,401,549)):
        for c in col['branches'][owner]['chunks']:
            lo=max(low,c['first']);hi=min(high,c['last'])
            if lo>hi:continue
            with np.load(checked(f.parent/owner/c['file'],c['sha256'])) as z:
                s=slice(lo-c['first'],hi-c['first']+1);q=z['qpos'][s,worlds];v=z['qvel'][s,worlds]
            for t,k in enumerate(range(lo,hi+1)):
                for i,w in enumerate(worlds):
                    r=law.measure(w,k,q[t,i],v[t,i],by[w,k]);a,b=r['offset_rad'];la,lb=r['lever_m_rad']
                    if a or b:assert la*a<0 and lb*b<0
                    rows.append(dict(world=w,control=k,margin_m=r['margin_m'],speed_m_s=r['forward_speed_m_s'],
                        projected_shortage_m=r['shortage_m'],left_offset_rad=a,right_offset_rad=b,left_lever=la,right_lever=lb))
    out=ROOT/'records/reports/getup-forward-support';out.mkdir(exist_ok=True)
    write_rows(out/'shadow-response.csv',rows)
if __name__=='__main__':main()
