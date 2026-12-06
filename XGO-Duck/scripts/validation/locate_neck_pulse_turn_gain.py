"""Locate changes in credited roll angle at common times and under specific support contacts."""
import csv
import numpy as np
from analyze_midroll_neck_response import write_csv
from test_roll_midpoint_neck_contact import route,KEY,ROLES,REPORT
from review_roll_landing_net_progress import read_window
from roll_metrics import progress

def main():
    node=route.read(route.PROJECT)['goal_execution'][KEY];src=route.ROOT/node['collection']
    raw=route.read(src,node['collection_sha256']);folder=src.parent
    with (REPORT/'world-results.csv').open() as f:rows=list(csv.DictReader(f))
    peak={r:{int(x['world']):float(x['peak_supported_deg']) for x in rows if x['role']==r and int(x['entered'])} for r in ROLES}
    ids=np.array(sorted(set.intersection(*(set(v) for v in peak.values()))))
    groups={'all':np.ones(len(ids),bool),'reference-margin-310-to-340':np.array([310<=.5*(peak[ROLES[0]][w]+peak[ROLES[1]][w])<=340 for w in ids])}
    trial={};native={}
    plan=route.read(folder/'protocol.json');neck=raw['qpos_joint_addresses'][plan['walking']['joint_names'].index('neck_pitch')]
    for role in ROLES:
        t=read_window(folder,dict(prefix=raw['prefix'],role=role,branch=raw['branches'][role]),ids,600,660,
                      ('quaternion','ground_contact','original_feet','head_contact','roll_phase','qpos'))
        if role==ROLES[0]:first={k:v[0].copy() for k,v in t.items()}
        else:
            for k in t:t[k][0]=first[k]
        geometric,supported,_=progress(t)
        always=dict(t,ground_contact=np.ones_like(t['ground_contact']));_,potential,_=progress(always)
        native[role]=(t['qpos'][1:,:,neck],np.diff(np.rad2deg(potential-supported),axis=0),t['head_contact'][1:])
        credit=np.diff(np.rad2deg(supported),axis=0)
        head=t['head_contact'][1:];foot=t['original_feet'][1:].any(-1);ground=t['ground_contact'][1:]
        labels=np.select([credit<0,ground&head&foot,ground&head,ground&foot,ground],['reverse','mixed','head','foot','other-ground'],default='air')
        trial[role]=(credit,labels,(t['roll_phase'][1:]==1)&(t['roll_phase'][:-1]==1))
    time=np.arange(1,61)*20
    profile=[]
    for ti,ms in enumerate(time):
        ix=np.logical_and.reduce([trial[role][2][ti] for role in ROLES])
        if not ix.any():continue
        values={}
        for role in ROLES:
            q,gap,h=native[role]
            values[role]=(float(np.mean(q[ti,ix])),float(np.mean(gap[ti,ix])),int(h[ti,ix].sum()),float(np.mean(trial[role][0][ti,ix])))
        a,b,c=[values[r] for r in ROLES]
        profile.append(dict(time_ms=int(ms),worlds=int(ix.sum()),neck_delta_rad=c[0]-(a[0]+b[0])/2,
            control1_uncredited_deg=a[1],control2_uncredited_deg=b[1],candidate_uncredited_deg=c[1],
            control1_head_count=a[2],control2_head_count=b[2],candidate_head_count=c[2],
            control1_credit_deg=a[3],control2_credit_deg=b[3],candidate_credit_deg=c[3]))
    write_csv(REPORT/'turn-profile.csv',profile)
    output=[];component=[]
    for name,selection in groups.items():
        for begin,end in [(400,540),(540,640),(640,760),(760,900),(900,1100)]:
            period=(time>begin)&(time<=end)
            keep=selection.copy()
            for _,_,active in trial.values():keep &= active[period].all(axis=0)
            assert keep.any()
            values={r:trial[r][0][period][:,keep] for r in ROLES}
            ys=[values[r].sum(axis=0) for r in ROLES];delta=ys[2]-(ys[0]+ys[1])/2
            output.append(dict(cohort=name,from_ms=begin,to_ms=end,worlds=int(keep.sum()),
                control1_mean_deg=float(ys[0].mean()),control2_mean_deg=float(ys[1].mean()),candidate_mean_deg=float(ys[2].mean()),
                paired_delta_mean_deg=float(delta.mean()),paired_delta_median_deg=float(np.median(delta))))
            for surface in ('head','foot','mixed','other-ground','air','reverse'):
                vals=[np.where(trial[r][1][period][:,keep]==surface,values[r],0).sum(axis=0).mean() for r in ROLES]
                component.append(dict(cohort=name,from_ms=begin,to_ms=end,worlds=int(keep.sum()),surface=surface,
                    control1_mean_deg=float(vals[0]),control2_mean_deg=float(vals[1]),candidate_mean_deg=float(vals[2]),
                    paired_delta_mean_deg=float(vals[2]-(vals[0]+vals[1])/2)))
            assert abs(sum(x['paired_delta_mean_deg'] for x in component[-6:])-float(delta.mean()))<1e-4
    write_csv(REPORT/'turn-window.csv',output);write_csv(REPORT/'turn-by-contact.csv',component)
    for x in output:
        print(x['cohort'],x['from_ms'],x['to_ms'],x['worlds'],round(x['paired_delta_mean_deg'],3),flush=True)

if __name__=='__main__':main()
