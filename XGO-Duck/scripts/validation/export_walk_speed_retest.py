"""Collect the scored command branches in small, portable tables. Large native traces stay local."""
from analyze_walk_speed_tracking import ROOT,ROLES,NAMES,read,digest,table,dump
import csv,sys
import numpy as np

stage='walk-speed-retest'
out=ROOT/"records/reports"/stage
cfg=read(ROOT/"configs/experiments/walk_speed_retest.json")
folder=ROOT/"records/evaluations"/cfg["source"]/cfg["repetition"]
targets=dict(zip(NAMES,[.15,.08,.08]))

def export():
    trials=read(out/"progress.json")
    results=[];measures=[];delivery=[];worlds=[];speeds=[];means=[]
    for role,seq in trials.items():
        shared=folder/role
        with np.load(shared/"entry/boundary.npz") as z:ready=z["ready"];eligible=z["eligible"]
        assert sum(ready)==(883 if role==ROLES[0] else 879)
        for arm,record in seq.items():
            p=shared/arm
            assert digest(p/'result.json')==record['sha256']
            a=read(p/"result.json")
            assert a['snapshot_sha256']==cfg['snapshots'][role]
            assert read(p/'receipt.json')['settings']==cfg["arms"][arm]
            labels=dict(role=role,arm=arm)
            results.append(dict(**labels,passed=int(record["passed"]),functional=int(a["passed"]),ready=a["admitted"],eligible=a['eligible'],complete=a['complete'],**{k:v['complete'] for k,v in a['commands'].items()}))
            completed=set(a['worlds'])
            groups=read(ROOT/'configs/experiments/walk_speed_route.json')['seven_command']['groups']
            for group,ids in groups.items():
                for i in ids:worlds.append(dict(**labels,command=group,world=i,ready=int(ready[i]),eligible=int(eligible[i]),complete=int(i in completed)))
            with (p/"speeds.csv").open(encoding='utf8') as f:sec=list(csv.DictReader(f))
            speeds.extend(sec)
            for name in NAMES:
                rows=[v for v in sec if v["command"]==name]
                ids=[int(v['world']) for v in rows]
                assert ids==[i for i in groups[name] if ready[i]]
                x=np.array([[float(v[f's{j:02}']) for j in range(1,21)] for v in rows])
                meta=a["commands"][name]
                metrics=dict(first=x[:,0].mean(),fourth=x[:,3].mean(),fifth=x[:,4].mean(),steady=x[:,5:].mean(),whole=x.mean(),full_mae=abs(x-targets[name]).mean(),steady_mae=abs(x[:,5:]-targets[name]).mean())
                for k in ['steady','full_mae','steady_mae']:assert abs(metrics[k]-meta[k])<1e-10
                measures.append(dict(**labels,command=name,n=len(rows),target=targets[name],input_final=meta['input_final'],**metrics))
                for j in range(20):means.append(dict(**labels,command=name,sec=j+1,mean=x[:,j].mean(),mae=abs(x[:,j]-targets[name]).mean()))
                if arm.startswith("original"):continue
                k=1326 if name=='forward' else 1125
                with np.load(p/f'readback-{k}.npz') as b,np.load(shared/'original-a'/f'readback-{k}.npz') as base:
                    col=48 if name=='forward' else 49
                    observed=abs(b['actor_input'][ids,col]-base['actor_input'][ids,col])>1e-6
                    assert observed.sum()==(len(ids) if arm=='combined' or (arm.startswith('forward')==(name=='forward')) else 0)
                    delivery.append(dict(**labels,command=name,k=k,n=len(ids),changed_input=observed.sum(),**{key:(abs(b[key][ids]-base[key][ids]).max(axis=1)>1e-5).sum() for key in ('raw','processed','motor')}))
    for name,data in [('groups',results),('performance',measures),('worlds',worlds),('seconds',means),('delivery',delivery),('speeds',speeds)]:
        if data:table(out/(name+'.csv'),data)
    print('Exported',len(results),'matched command branches',len(speeds),'speed profiles')
if __name__=='__main__':export()
