"""Check identical pre-action histories and isolate exposed from unexposed roll trajectories."""
from analyze_walk_speed_tracking import ROOT,ROLES,table,read,dump,digest
import numpy as np
STAGE='roll-hip-approach'
OUT=ROOT/'records/reports'/STAGE
RAW=ROOT/'records/evaluations'/STAGE
def main():
    cfg=read(ROOT/'configs/experiments/roll_hip_approach.json')
    plan=read(ROOT/'configs/experiments/walk_stance_route.json')
    fw=np.zeros(896,bool);fw[plan['seven_command']['groups']['forward']]=True
    runs={};stats=[];obs=[];timing=[];events=[];poses={}
    for role in ROLES:
        starts={};proof={};lookup={};traces={}
        for arm in cfg['arms']:
            folder=RAW/role/arm
            receipt=proof[arm]=read(folder/'receipt.json')
            assert receipt['solver']==820 and receipt['snapshot']['physical']['counters']==[639,3195]
            assert receipt['snapshot']==proof['control-a']['snapshot']
            for key in ('decision','response','hip'):
                assert digest(folder/(key+'.npz'))==receipt[key]
            a=dict(np.load(folder/'decision.npz'));t=traces[arm]=dict(np.load(folder/'response.npz'))
            for k in ('raw','obs','before','eligible'):np.testing.assert_array_equal(a[k],starts.setdefault(k,a[k]))
            for k in ('qvel','qpos','angle','supported','ground','feet','target','finished'):
                np.testing.assert_array_equal(t[k][0],starts.setdefault(k,t[k][0]))
            init=t['initial'];np.testing.assert_array_equal(init,starts.setdefault('initial',init))
            np.testing.assert_array_equal(t['k'],np.arange(639,701))
            speed=t['qvel'][0,:,8];mask=init&(speed>9)
            np.testing.assert_array_equal(mask,a['eligible'])
            dest=a['before'].copy()
            if arm=='approach':dest[mask,2]-=.02;dest[mask,11]+=.02
            np.testing.assert_array_equal(a['after'],dest)
            np.testing.assert_array_equal(t['target'][1],dest)
            assert t['load'].shape==(180,896,2) and np.max(t['depth'][:,init])<=.005
            angle=np.minimum(t['angle'],t['supported'])
            loss=np.maximum(0,np.diff(t['angle'],axis=0))*(~t['ground'][1:])
            lost=loss[2:7].sum(0)
            peak=angle.max(0);reached=t['finished'][-1];contact=t['ground'][4]
            for w in np.flatnonzero(init):
                obs.append(dict(role=role,arm=arm,world=w,forward=int(fw[w]),exposed=int(mask[w]),speed639=speed[w],
                    left=dest[w,2],right=dest[w,11],speed640=t['qvel'][1,w,8],contact643=int(contact[w]),
                    miss642_646=lost[w],done=int(reached[w]),peak=peak[w],depth_mm=1000*t['depth'][:,w].max()))
            for name,sub in [('all',init),('forward',init&fw),('exposed',mask),('other',init&~mask),('exposed_forward',mask&fw)]:
                row=dict(role=role,arm=arm,group=name,n=int(sub.sum()),speed640=float(np.mean(t['qvel'][1,sub,8])),
                    contact643=int(contact[sub].sum()),miss642_646=float(lost[sub].mean()),done=int(reached[sub].sum()))
                stats.append(row);lookup[arm,name]=row
            for j,k in enumerate(t['k'][1:9],1):
                force=t['load'][20*(j-1):20*j,mask]
                timing.append(dict(role=role,arm=arm,k=k,exposed=int(mask.sum()),contact=int(t['ground'][j,mask].sum()),
                    left_bw=force[:,:,0].mean(),right_bw=force[:,:,1].mean(),unloaded_ms=((force.sum(2)<=.01).sum(0)).mean(),
                    mean_lost_angle=loss[j-1,mask].mean(),mean_speed=t['qvel'][j,mask,8].mean()))
        checks={}
        for name in ['all','forward','exposed']:
            a,b,x=[lookup[k,name] for k in cfg['arms']]
            checks[name+'_done']=x['done']>=max(a['done'],b['done'])
            if name!='forward':
                checks[name+'_contact']=x['contact643']>max(a['contact643'],b['contact643'])
                checks[name+'_lost']=x['miss642_646']<min(a['miss642_646'],b['miss642_646'])
        changes={}
        for name,test in [('done',lambda t:t['finished'][-1]),('contact',lambda t:t['ground'][4])]:
            a,b,x=[test(traces[k]) for k in cfg['arms']]
            changes[name]=dict(gain=np.flatnonzero(mask&x&~a&~b).tolist(),loss=np.flatnonzero(mask&~x&a&b).tolist(),
                disagree=int((mask&(a^b)).sum()))
        focus=sorted(set([82,94,461,725,768])|set(changes['done']['gain'])|set(changes['done']['loss'])|
            set(changes['contact']['gain'][:1])|set(changes['contact']['loss'][:1]))
        poses[role]=np.stack([t['qpos'][:,focus] for t in traces.values()]);poses[role+'_ids']=focus
        for arm,t in traces.items():
            for w in focus:
                for j,k in enumerate(t['k']):
                    events.append(dict(role=role,arm=arm,world=w,k=k,exposed=int(mask[w]),left=int(t['feet'][j,w,0]),right=int(t['feet'][j,w,1]),
                        ground=int(t['ground'][j,w]),speed=t['qvel'][j,w,8],eff=min(t['angle'][j,w],t['supported'][j,w]),
                        peak=np.minimum(t['angle'][:j+1,w],t['supported'][:j+1,w]).max()))
        print(role,checks)
        runs[role]=dict(proof=proof,changes=changes,checks=checks,passed=all(checks.values()))
    np.savez_compressed(OUT/'poses.npz',**poses)
    for f,values in [('summary',stats),('worlds',obs),('timing',timing),('cases',events)]:table(OUT/(f+'.csv'),values)
    dump(OUT/'decision.json',dict(roles=runs,passed=all(r['passed'] for r in runs.values()),learning_updates=0,hardware_io=False))
if __name__=='__main__':main()
