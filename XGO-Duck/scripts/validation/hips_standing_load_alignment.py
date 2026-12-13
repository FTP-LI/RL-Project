"""Inspect actual hip target persistence across both sets of full same-state tests."""
from review_standing_transfer_repeatability import source,verified,window,motor,read,table,ROOT
import csv,numpy as np
OUT=ROOT/'records/reports/standing-load-alignment'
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
                    if w in (531,672,677,439):rows.append(line)
                    seq.append(line)
                # Fixed relative window, each transfer contributes one measurement.
                group=seq[42:56]
                assert len(group)==14
                stats.append(dict(stage=stage,role=role,world=w,hold=good[role,w],entry=entry,
                    median_abs_yaw=np.median([abs(z['yaw']) for z in group]),
                    median_abs_pitch=np.median([abs(z['pitch']) for z in group]),
                    dual=sum(z['left']*z['right'] for z in group),
                    **{k+'_median_abs_lead':np.median([abs(z[k+'_lead']) for z in group]) for k in ('lp','rp','ly','ry')}))
    table(OUT/'hip-steps.csv',rows);table(OUT/'hip-transfers.csv',stats)
    for stage in sorted(set(r['stage'] for r in stats)):
        for ok in (0,1):
            group=[r for r in stats if r['stage']==stage and r['hold']==ok]
            print(stage,ok,len(group),np.round([np.median([r[k] for r in group]) for k in list(stats[0])[5:]],4))
if __name__=='__main__':main()
