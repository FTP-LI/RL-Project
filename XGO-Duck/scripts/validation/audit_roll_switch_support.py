"""Compare both timed exits and the landing controller at the same physical state."""
from pathlib import Path
import json
import numpy as np
from analyze_walk_speed_tracking import ROOT,read,digest,table
OUT=ROOT/'records/reports/roll-switch-support'
RAW=ROOT/'records/evaluations'/OUT.name
OLD=RAW.parent/'roll-head-slew'
def main():
    before=read(RAW/'fork.json')
    hist=read(OLD/'fork.json')
    assert before['physical']['counters']==hist['physical']['counters']==[685,3425]
    z=dict(np.load(RAW/'approach.npz'))
    assert z['qpos'].shape==(26,896,21)
    old=OLD/'timer-a'/'response.npz'
    assert digest(old)==read(OUT.parent/'roll-head-slew/audit.json')['proof']['timer-a']['response']
    records=[];timeline=[];proof={};same={};poses={}
    prev=dict(np.load(old))
    def record(tag,t,historical=False):
        m=t['initial'];early=t['early']
        off=~t['feet'].all(-1)
        assert (early<=m).all() and t['depth'][:,m].max()<=.005
        gyro=np.linalg.norm(t['gyro'],axis=-1)
        for w in np.flatnonzero(m):
            records.append(dict(arm=tag,world=w,early=int(early[w]),best=int(t["dwell"][:,w].max()),dwell=int(t['dwell'][-1,w]),landed=int(t['landed'][w]),off=int(off[:,w].sum()),
                off20=int(off[:20,w].sum()),head_peak=np.abs(t['speed'][1:21,w]).max(),gyro_peak=gyro[:20,w].max(),
                head_change=float(abs(t['targets'][0,w,0]-t['targets'][0,w,2])),
                start_yaw=float(t['qpos'][0,w,int(t['joint'])]),start_diff=float(np.max(abs(t['qpos'][0,w]-prev['qpos'][0,w])))))
        for j,k in enumerate(t['k']):
            w=782
            load=t['force'][j*10:j*10+10,w].mean(0) if not historical and j<20 else ['','']
            timeline.append(dict(arm=tag,k=k,left=int(t['feet'][j,w,0]),right=int(t['feet'][j,w,1]),gyro=gyro[j,w],
                yaw=t['qpos'][j+1,w,int(t['joint'])],target=t['targets'][j,w,2],rate=t['speed'][j+1,w],dwell=t['dwell'][j,w],left_bw=load[0],right_bw=load[1]))
        print(tag,m.sum(),early.sum(),(t['landed']&early).sum(),off[:,early].any(0).sum(),np.flatnonzero(early&~t['landed'])[:12],off[:,782].sum())
        poses[tag]=t["qpos"][:,[782,196,750]]
    record('historical',prev,True)
    idx=int(prev['joint'])
    poses['prefix']=z['qpos'][:,[782,196,750]]
    for i in range(26):
        w=782
        timeline.append(dict(arm='prefix',k=660+i,left=int(z['feet'][i,w,0]),right=int(z['feet'][i,w,1]),
            gyro=np.linalg.norm(z['gyro'][i,w]),yaw=z['qpos'][i,w,idx],target='',rate=z['qvel'][i,w,idx-1],dwell='',left_bw='',right_bw=''))
    for arm in ['timer-a','timer-b','event']:
        x=RAW/arm;rec=read(x/'receipt.json');proof[arm]=rec
        assert rec['snapshot']==before and rec['solver']==1300
        for name in ['response','decision']:assert digest(x/(name+'.npz'))==rec[name]
        t=dict(np.load(x/'response.npz'));first=dict(np.load(x/'decision.npz'))
        assert t['force'].shape==(200,896,2) and np.isfinite(t['force']).all()
        np.testing.assert_array_equal(t['qpos'][0],z['qpos'][-1])
        np.testing.assert_array_equal(t['k'],np.arange(686,816))
        for k in (['old'] if arm=='event' else ['obs','raw','old','before']):
            np.testing.assert_array_equal(first[k],same.setdefault(k,first[k]))
        for k in ['initial','early']:np.testing.assert_array_equal(t[k],same.setdefault(k,t[k]))
        record(arm,t)
    np.savez_compressed(OUT/'poses.npz',**poses)
    table(OUT/'cases.csv',records);table(OUT/'timeline.csv',timeline)
    (OUT/'receipt.json').write_text(json.dumps(dict(proof=proof,historical=hist,approach=digest(RAW/'approach.npz'),
        same_snapshot=before==hist,hardware_io=False,learning_updates=0),indent=2))
if __name__=='__main__':main()
