"""Separate the first changed step, contact-weighted angle window and later roll completion."""
from analyze_walk_speed_tracking import ROOT,ROLES,read,dump,digest,table
import numpy as np
NAME='roll-neck-support-step'
OUT=ROOT/'records/reports'/NAME
RAW=ROOT/'records/evaluations'/NAME
PLAN=read(ROOT/'configs/experiments/walk_stance_route.json')
def main():
    forward=np.zeros(896,bool);forward[PLAN['seven_command']['groups']['forward']]=True
    stats=[];worlds=[];means=[];examples=[];receipt={};poses={}
    for role in ROLES:
        seed={};matches=[];rec={};runs=[]
        for arm in ('control-a','control-b','pulse'):
            folder=RAW/role/arm
            x=rec[arm]=read(folder/'receipt.json')
            assert x['solver']==820 and x['snapshot']['physical']['counters']==[624,3120]
            assert x['snapshot']==rec['control-a']['snapshot']
            for n in ('decision','response','hip'):assert digest(folder/(n+'.npz'))==x[n]
            first=dict(np.load(folder/'decision.npz'));t=dict(np.load(folder/'response.npz'))
            runs.append(t)
            for k in ['obs','raw','before']:np.testing.assert_array_equal(first[k],seed.setdefault(k,first[k]))
            for k in ('target','qpos','qvel','angle','supported','ground','head'):
                np.testing.assert_array_equal(t[k][0],seed.setdefault(k,t[k][0]))
            init=t['initial']
            np.testing.assert_array_equal(init,seed.setdefault('initial',init))
            expected=first['before'].copy()
            if arm=='pulse':expected[init,5]+=.02
            np.testing.assert_array_equal(first['after'],expected)
            np.testing.assert_array_equal(t['target'][1],expected)
            np.testing.assert_array_equal(t['k'],np.arange(624,671))
            assert t['depth'][:,init].max()<=.005 and t['load'].shape==(100,896)
            peak=np.minimum(t['angle'],t['supported']).max(0)
            missed=np.maximum(0,np.diff(t['angle'],axis=0))*(~t['ground'][1:])
            total=missed[:22].sum(0)
            contact=t['ground'][1]
            ok=t['finished'][-1]
            matches.append((contact,ok))
            for w in np.flatnonzero(init):
                worlds.append(dict(role=role,arm=arm,world=w,forward=int(forward[w]),on625=int(contact[w]),
                    head625=int(t['head'][1,w]),angle625=missed[0,w],miss_to646=total[w],peak=peak[w],done=int(ok[w]),
                    neck624=t['qpos'][0,w,12],target=t['target'][1,w,5],neck625=t['qpos'][1,w,12],
                    loaded_ms=(t['load'][:20,w]>.01).sum(),mean_bw=t['load'][:20,w].mean()))
            for k in range(1,47):
                means.append(dict(role=role,arm=arm,k=k+624,off=(init&~t['ground'][k]).sum(),head=(init&t['head'][k]).sum(),
                    mean_missed=missed[k-1,init].mean(),cumulative=missed[:k,init].sum(0).mean(),done=(init&t['finished'][k]).sum(),
                    mean_neck=t['qpos'][k,init,12].mean(),mean_pitch=t['gyro'][k,init,1].mean()))
            for group,mask in [('all',init),('forward',init&forward)]:
                line=dict(role=role,arm=arm,group=group,n=mask.sum(),contact=(mask&contact).sum(),mean_bw=t['load'][:20,mask].mean(),
                    mean_missed=total[mask].mean(),peak_mean=peak[mask].mean(),done=(ok&mask).sum())
                stats.append(line);print(line)
        (a,u),(b,v),(c,w)=matches
        gained=init&c&~a&~b;lost=init&~c&a&b
        plus=init&w&~u&~v;minus=init&~w&u&v
        report=dict(source=rec,disagree=int((init&(a^b)).sum()),gained=np.flatnonzero(gained).tolist(),lost=np.flatnonzero(lost).tolist(),
            final_gained=np.flatnonzero(plus).tolist(),final_lost=np.flatnonzero(minus).tolist())
        tests=[z for z in stats if z['role']==role]
        passed=True
        for group in ['all','forward']:
            m,n,p=[z for z in tests if z['group']==group]
            passed=passed and p['done']>=max(m['done'],n['done'])
            if group=='all':passed=passed and p['contact']>max(m['contact'],n['contact'])
        report.update(passed=bool(passed))
        receipt[role]=report
        focus=sorted({82,94,461,725,768}|set(np.flatnonzero(plus|minus).tolist())|set(np.flatnonzero(gained)[:1].tolist())|set(np.flatnonzero(lost)[:1].tolist()))
        poses[role]=np.stack([z['qpos'][:,focus] for z in runs])
        poses[role+'_ids']=focus
        for arm,t in zip(rec,runs):
            for w in focus:
                for j,k in enumerate(t['k']):
                    examples.append(dict(role=role,arm=arm,world=w,k=k,contact=int(t['ground'][j,w]),head=int(t['head'][j,w]),
                        peak_so_far=np.minimum(t['angle'][:j+1,w],t['supported'][:j+1,w]).max(),angle=t['angle'][j,w],supported=t['supported'][j,w],
                        neck=t['qpos'][j,w,12],target=t['target'][j,w,5],speed=t['qvel'][j,w,11]))
    for name,rows in [('summary',stats),('worlds',worlds),('timing',means),('cases',examples)]:table(OUT/(name+'.csv'),rows)
    np.savez_compressed(OUT/'poses.npz',**poses)
    dump(OUT/'decision.json',dict(results=receipt,passed=all(z['passed'] for z in receipt.values()),learning_updates=0,hardware_io=False))
if __name__=='__main__':main()
