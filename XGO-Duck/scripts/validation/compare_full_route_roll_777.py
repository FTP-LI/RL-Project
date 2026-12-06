"""Compare the same development scene under the identical 540–640 ms pulse in three releases."""
import csv
import numpy as np
from analyze_midroll_neck_response import write_csv
from review_roll_landing_net_progress import read_window
from roll_metrics import progress
import run_neck_contact_full_route as full

def main():
    dev=full.dev;nodes=dev.read(dev.PROJECT)['goal_execution'];rows=[];admission=[]
    for key,roles in [(full.short.KEY,[full.short.ROLES[-1]]),(full.KEY,dev.ROLES)]:
        node=nodes[key];src=dev.ROOT/node['collection'];raw=dev.read(src,node['collection_sha256'])
        folder=src.parent;cfg=dev.read(folder/'protocol.json');groups=cfg['seven_command']['groups']
        for role in roles:
            arm=raw['branches'][role];b=dict(prefix=raw['prefix'],role=role,branch=arm)
            group=np.array(groups['strafe-left']);eligible=set(arm['command_entry_worlds'])
            first=dev.ROLES[0] if key==full.short.KEY else role
            original=dict(prefix=raw['prefix'],role=first,branch=raw['branches'][first])
            standing=read_window(folder,original,group,600,600,('mode',))['mode'][0]==1
            for w,ok in zip(group,standing):
                if int(w) not in eligible:admission.append(dict(stage=key,role=role,scene=int(w),roll_entrance=int(ok)))
            tr=read_window(folder,b,[777],600,750,('qpos','quaternion','ground_contact','head_contact','original_feet','roll_phase'))
            if first!=role:
                for field in tr:tr[field][0]=read_window(folder,original,[777],600,600,(field,))[field][0]
            geometric,credited,_=progress(tr);_,pot,_=progress(dict(tr,ground_contact=np.ones_like(tr['ground_contact'])))
            q=tr['qpos'][:,0];idx=raw['qpos_joint_addresses'][cfg['walking']['joint_names'].index('neck_pitch')]
            for j in range(len(q)):
                rows.append(dict(stage=key,role=role,scene=777,ms=j*20,phase=int(tr['roll_phase'][j,0]),neck_rad=float(q[j,idx]),
                    head=int(tr['head_contact'][j,0]),ground=int(tr['ground_contact'][j,0]),feet=int(tr['original_feet'][j,0].sum()),
                    geometric_deg=float(np.rad2deg(geometric[j,0])),head_or_other_ground_deficit_deg=float(np.rad2deg(pot[j,0]-credited[j,0])),
                    supported_deg=float(np.rad2deg(credited[j,0]))))
    write_csv(full.REPORT/'case777.csv',rows);write_csv(full.REPORT/'left-entry-misses.csv',admission)
    cmp=[]
    for role in [full.short.ROLES[-1],*dev.ROLES]:
        series=[r for r in rows if r['role']==role]
        for lo,hi in [(0,400),(400,540),(540,640),(640,760),(760,900),(900,1100)]:
            a,b=[next(r for r in series if r['ms']==ms) for ms in (lo,hi)]
            cmp.append(dict(role=role,from_ms=lo,to_ms=hi,forward_deg=b['geometric_deg']-a['geometric_deg'],
                missed_contact_deg=b['head_or_other_ground_deficit_deg']-a['head_or_other_ground_deficit_deg'],
                supported_deg=b['supported_deg']-a['supported_deg']))
    write_csv(full.REPORT/'case777-windows.csv',cmp)
    print([(r['role'],r['from_ms'],round(r['missed_contact_deg'],2)) for r in cmp],flush=True)

if __name__=='__main__':main()
