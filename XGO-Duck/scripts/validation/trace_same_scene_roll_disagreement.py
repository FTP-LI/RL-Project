"""Compare opposite outcomes of identical scenes in the two unmodified roll repeats."""
import csv
from collections import Counter
import numpy as np
from review_roll_landing_net_progress import read_window
from roll_metrics import progress
from test_roll_entry_knee_pulse import route,KEY,REPORT,ROLES


def main():
    decision=route.read(REPORT/'decision.json')
    worlds=decision['reference_disagreement']
    node=route.read(route.PROJECT)['goal_execution'][KEY]
    path=route.ROOT/node['collection'];raw=route.read(path,node['collection_sha256']);folder=path.parent
    trials=[];rows=[]
    for role in ROLES[:2]:
        tr=read_window(folder,dict(prefix=raw['prefix'],role=role,branch=raw['branches'][role]),worlds,600,1050,
                       ('quaternion','ground_contact','head_contact','original_feet','roll_phase'))
        if trials:
            for k in tr:tr[k][0]=trials[0][0][k][0]
        geometric,supported,_=progress(tr)
        # Evaluate the same tilt weighting with continuous contact. This algebraically
        # splits total rotation into pose-weight loss and contact-weight loss.
        always=dict(tr,ground_contact=np.ones_like(tr['ground_contact']))
        _,potential,_=progress(always)
        trials.append((tr,*np.degrees([geometric,potential,supported])))
    for i,w in enumerate(worlds):
        success=next(j for j,v in enumerate(trials) if v[0]['roll_phase'][-1,i]==3)
        win,loss=trials[success],trials[1-success]
        # Only compare the same elapsed time while both policies are still rolling.
        both=(win[0]['roll_phase'][:,i]==1)&(loss[0]['roll_phase'][:,i]==1)
        indices=np.flatnonzero(both)
        assert len(indices) and np.all(np.diff(indices)==1)
        at=indices[np.argmax(win[3][indices,i])]
        g,p,c=[v[at,i]-u[at,i] for v,u in zip(win[1:],loss[1:])]
        gain=dict(rotation=float(g),tilt_weight=float(p-g),ground_contact=float(c-p))
        assert abs(sum(gain.values())-c)<1e-3
        lead=win[3][:,i]-loss[3][:,i]
        earlier=[k for k in indices[:-1] if lead[k]>=3 and lead[k+1]>=3 and both[k+1]]
        first=earlier[0] if earlier else None
        if first is not None:
            feet=win[0]['original_feet'][first,i]
            surface='+'.join(s for s,x in zip(('head','left','right'),[win[0]['head_contact'][first,i],*feet]) if x) or 'none'
        else:surface=''
        missing=indices[(win[0]['ground_contact'][indices,i])&~loss[0]['ground_contact'][indices,i]]
        missing=missing[missing<=at]
        inc=np.diff(loss[2][:,i]-loss[3][:,i],prepend=0)
        missing=missing[inc[missing]>1.]
        worst=int(missing[np.argmax(inc[missing])]) if len(missing) else None
        support=''
        if worst is not None:
            support='+'.join(s for s,x in zip(('head','left','right'),[win[0]['head_contact'][worst,i],*win[0]['original_feet'][worst,i]]) if x) or 'other'
        rows.append(dict(critical_ms=worst*20 if worst is not None else '',retained_surface=support,
            uncredited_at_critical_deg=float(inc[worst]) if worst is not None else '',world=w,success_repeat=ROLES[success],comparison_ms=int(at)*20,
            successful_supported_deg=float(win[3][at,i]),unsuccessful_supported_deg=float(loss[3][at,i]),
            support_lead_deg=float(c),rotation_contribution_deg=gain['rotation'],tilt_contribution_deg=gain['tilt_weight'],
            contact_contribution_deg=gain['ground_contact'],largest_positive_term=max(gain,key=gain.get) if c>0 else 'no-positive-lead',
            first_two_frame_lead_3deg_ms=int(first)*20 if first is not None else '',successful_contact_at_lead=surface))
    with (REPORT/'same-scene-decomposition.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(len(rows),Counter(r['largest_positive_term'] for r in rows),flush=True)


if __name__=='__main__':main()
