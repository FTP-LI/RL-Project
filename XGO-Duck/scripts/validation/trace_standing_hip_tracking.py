"""Inspect actual hip target persistence across both sets of full same-state tests."""
from review_standing_transfer_repeatability import source,verified,window,motor,read,table,ROOT
import csv,numpy as np
OUT=ROOT/'records/reports/standing-hip-tracking'
def main():
    rows=[];stats=[]
    for stage in ('standing-pitch-brake','standing-load-alignment'):
        d,c,cfg,proof=source(stage)
        with (OUT.parent/stage/'worlds.csv').open() as stream:
            good={(r['role'],int(r['world'])):int(r['terminal']) for r in csv.DictReader(stream)}
        for role,b in c['branches'].items():
            p=d/role
            tr=window(p,b,331,550)
            target,_=motor(p,b)
            names=cfg['walking']['joint_names']
            ids=[names.index(n) for n in ('left_hip_pitch','right_hip_pitch','left_hip_yaw','right_hip_yaw')]
            addr=np.asarray(c['qpos_joint_addresses'])[ids]
            events=read(verified(p/'pivot-journal/dwell-events.json',b['dwell-events.json']))
            for w in proof['worlds']:
                entry=next((x['control'] for x in events[str(w)] if x['entry']),None)
                if entry is None:continue
                seq=[]
                for k in range(entry, min(entry+101,550)):
                    i=k-331
                    q=tr['qpos'][i,w,addr]
                    v=tr['qvel'][i,w]
                    prior=target[k-101,w,ids];now=target[k-100,w,ids]
                    line=dict(stage=stage,role=role,world=w,hold=good[role,w],k=k,relative=k-entry,
                        yaw=v[5],pitch=v[4],speed=np.linalg.norm(v[3:6]),left=int(tr['original_feet'][i,w,0]),right=int(tr['original_feet'][i,w,1]))
                    for j,prefix in enumerate(('lp','rp','ly','ry')):
                        line[prefix+'_angle']=q[j];line[prefix+'_prior']=prior[j];line[prefix+'_next']=now[j]
                        line[prefix+'_lead']=prior[j]-q[j];line[prefix+'_speed']=v[addr[j]-1]
                    seq.append(line)
                assert len(seq)==101
                def first(test,start=0,stop=55):
                    return next((u['relative'] for u in seq[start:stop+1] if test(u)),None)
                def dual_lead(u):
                    return u['left'] and u['right'] and u['lp_lead']>.16 and u['lp_next']>u['lp_prior']
                lead=first(dual_lead,24)
                prior=first(dual_lead)
                yaw=first(lambda u:abs(u['yaw'])>1)
                after=first(lambda u:abs(u['yaw'])>1,lead or 0,100) if lead is not None else None
                stats.append(dict(stage=stage,role=role,world=w,hold=good[role,w],entry=entry,
                    first_lead=prior,lead_24_55=lead,yaw_onset=yaw,yaw_after=after,
                    lead_before_yaw=int(lead is not None and after is not None and (yaw is None or lead<yaw))))
                rows.extend(seq)
    assert len(stats)==66
    table(OUT/'observations.csv',rows);table(OUT/'events.csv',stats)
if __name__=='__main__':main()
