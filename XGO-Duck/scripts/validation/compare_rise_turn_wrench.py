"""Keep the old 149-step cases separate. Only compare measured contributions when present."""
from force_rise_turn_wrench import *
local=out.parent/'rise-knee-phase'
past=out.parent/'rise-knee-batch'
history=out.parent/'rise-turn-history'
timeline=rows(history/'motion.csv')
pulses=rows(out/'impulses.csv')
def one(data,**kwargs):
    a=[r for r in data if all(str(r[k])==str(v) for k,v in kwargs.items())]
    assert len(a)==1,kwargs
    return a[0]
def nstep(source,role,w,k):
    return one(rows(source/'motion.csv'),role=role,world=w,k=k)
def find_entry(source,role,w):
    return one(rows(source/'handoff.csv'),role=role,world=w)
summary=[];moments=[];heads=[]
for case,source in [('local',local),('prior',past),('observed',out)]:
    for rep,role in enumerate((('alternate-a','alternate-b') if case=='local' else roles)):
        for w in [677,297]:
            if source==local:
                s=one(rows(local/'scores.csv'),arm=role,tag=w)
                k=int(s['entry']);first=int(s['start']);changed=int(s['changed'])
                score=int(s['stable'])
                readings=[r for r in rows(local/'motion.csv') if r['arm']==role and int(r['tag'])==w]
                vx=one(readings,k=401)
                omega=float(vx['speed']);norm='phase'
                get=lambda r:(int(r['head']),float(r['phase']),float(r['left']),float(r['right']))
            else:
                s=find_entry(source,role,w)
                first=int(s['eligible']);k=int(s['entry']);changed=int(s['effective'])
                score=int(one(rows(source/'focus.csv'),role=role,world=w)['stable_controls'])
                readings=[r for r in rows(source/'loads.csv') if r['role']==role and int(r['world'])==w]
                omega=float(one(readings,k=401)['body_speed'])
                get=lambda r:(int(r['head_contact']),float(r['phase']),float(r['left_bw']),float(r['right_bw']))
            brief=dict(series=case,role=role,world=w,first=first,entry=k,changed=changed,hold=score,omega_401=omega)
            for step in range(347,358):
                row=one(readings,k=step)
                head,knee,L,R=get(row)
                heads.append(dict(**brief,k=step,head=head,phase_deg=knee,ready=int(row['ready']),left_bw=L,right_bw=R))
            summary.append(brief)
            if w!=677:continue
            for lo,hi in limits:
                hist='';left='';right='';net=''
                if case!='observed':
                    def angular(t):return float(one(timeline,role=role,k=t)['H_z'])
                    hist=round(1000*(angular(hi)-angular(lo)),6)
                if case!='prior':
                    p=one(pulses,role=role,world=w,lo=lo,hi=hi)
                    left,right,net=[float(p[key+'_mNms']) for key in ('left','right','total')]
                    if case=='local':assert abs(hist-net)<.05
                moments.append(dict(**brief,lo=lo,hi=hi,delta_H_mNms=hist,left_mNms=left,right_mNms=right,integrated_mNms=net))
check(out/'cases.csv',summary);check(out/'handoff_clock.csv',heads);check(out/'turn_windows.csv',moments)
print('Verified',len(summary),'paired histories,',len(heads),'guard samples and',len(moments),'turn windows')
