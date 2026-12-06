"""Check measured response on paired scenes chosen before the neck intervention."""
import csv
import numpy as np
from test_roll_midpoint_neck_contact import KEY,ROLES,REPORT,route
from review_roll_landing_net_progress import read_window
from roll_metrics import progress


def write_csv(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)


def main():
    node=route.read(route.PROJECT)['goal_execution'][KEY];source=route.ROOT/node['collection']
    raw=route.read(source,node['collection_sha256']);folder=source.parent;cfg=route.read(folder/'protocol.json')
    prior=route.ROOT/'records/reports/roll-entry-knee-pulse/same-scene-decomposition.csv'
    with prior.open() as f:cases=[r for r in csv.DictReader(f) if r['retained_surface']=='head']
    ids=[int(r['world']) for r in cases];assert len(ids)==len(set(ids))==22
    joint=cfg['walking']['joint_names'].index('neck_pitch');addr=raw['qpos_joint_addresses'][joint]
    roles={};rows=[];time_rows=[]
    for role in ROLES:
        tr=read_window(folder,dict(prefix=raw['prefix'],role=role,branch=raw['branches'][role]),ids,600,675,
               ('qpos','ground_contact','head_contact','head_penetration_m','quaternion','roll_phase'))
        if roles:
            for k in tr:tr[k][0]=roles[ROLES[0]][k][0]
        _,credited,_=progress(tr);tr['credited']=np.rad2deg(credited);roles[role]=tr
        for ci,w in enumerate(ids):
            for step in range(20,46):
                time_rows.append(dict(role=role,world=w,time_ms=20*step,neck_rad=tr['qpos'][step,ci,addr],
                        head=int(tr['head_contact'][step,ci]),ground=int(tr['ground_contact'][step,ci]),
                        penetration_mm=1000*tr['head_penetration_m'][step,ci],support_deg=tr['credited'][step,ci]))
    for i,r in enumerate(cases):
        step=int(r['critical_ms'])//20
        for role in ROLES:
            tr=roles[role];y=tr['qpos'][:,i,addr]
            rows.append(dict(role=role,world=ids[i],prior_event_ms=int(r['critical_ms']),
                head_at_prior_event=int(tr['head_contact'][step,i]),ground_at_prior_event=int(tr['ground_contact'][step,i]),
                head_samples_580_640ms=int(tr['head_contact'][29:33,i].sum()),neck_rad_at_640ms=float(y[32]),
                neck_change_540_640ms_rad=float(y[32]-y[27]),supported_at_1000ms_deg=float(tr['credited'][50,i])))
    write_csv(REPORT/'previous-head-cases.csv',rows)
    write_csv(REPORT/'contact-series.csv',time_rows)
    summary={}
    for role in ROLES:
        take=[r for r in rows if r['role']==role]
        summary[role]=dict(head_at_previous_event=sum(r['head_at_prior_event'] for r in take),
                 head_samples=sum(r['head_samples_580_640ms'] for r in take))
    y=[np.array([r['neck_change_540_640ms_rad'] for r in rows if r['role']==role]) for role in ROLES]
    delta=y[-1]-(y[0]+y[1])/2
    route.write(REPORT/'response.json',dict(previous_cases=ids,roles=summary,
                median_delta_neck_response_rad=float(np.median(delta)),positive_response_scenes=int((delta>0).sum()),
                comparison='candidate displacement minus mean of two control displacements, 540-640 ms'))
    print(summary,'median change',np.median(delta),flush=True)

if __name__=='__main__':main()
