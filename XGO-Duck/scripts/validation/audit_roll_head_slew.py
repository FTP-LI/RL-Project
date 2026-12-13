"""Check identical observations and network outputs before scoring the first 130 timer steps."""
from pathlib import Path
import numpy as np,csv,json,hashlib,statistics
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/roll-head-slew'
RAW=ROOT/'records/evaluations'/OUT.name
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    prefix=read(RAW/'fork.json');starts={};proof={}
    assert prefix['physical']['counters']==[685,3425]
    measures=[];events=[];special=[];plots=[];poses=[]
    for arm in ['timer-a','timer-b','head-slew']:
        x=RAW/arm;rec=read(x/'receipt.json')
        assert rec['snapshot']==prefix and rec['solver']==1300
        proof[arm]=rec
        for name in ['response','decision']:assert sha(x/(name+'.npz'))==rec[name]
        t=dict(np.load(x/'response.npz'));first=dict(np.load(x/'decision.npz'))
        for k in ['obs','raw','old','before']:
            np.testing.assert_array_equal(first[k],starts.setdefault(k,first[k]))
        for k,value in [('qpos',t['qpos'][0]),('speed',t['speed'][0]),('initial',t['initial']),('early',t['early'])]:
            np.testing.assert_array_equal(value,starts.setdefault(k,value))
        np.testing.assert_array_equal(t['k'],np.arange(686,816))
        initial=t['initial'];idx=int(t['joint']);early=t['early']
        assert (early<=initial).all() and (t['landed']<=initial).all()
        assert t['depth'][:,initial].max()<=.005
        prev,demand,actual=t['targets'].transpose(2,0,1)
        np.testing.assert_array_equal(prev[1:],actual[:-1])
        expected=demand.copy()
        if arm=='head-slew':expected[:,initial]=prev[:,initial]+np.clip(demand[:,initial]-prev[:,initial],-.04,.04)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-7)
        mask=first['before']!=first['after']
        assert not np.delete(mask,7,axis=1).any()
        assert int(mask.sum())==(int((expected[0]!=demand[0]).sum()))
        step=np.abs(actual-prev)
        speed=abs(t['speed'][1:]);gyro=np.linalg.norm(t['gyro'],axis=2);lost=~t['feet'].all(2)
        cases=np.flatnonzero(initial)
        if not poses:
            # Choose a typical timer-a case before examining the other arms.
            valid=np.flatnonzero(early)
            w=int(valid[np.argmin(abs(step[0,valid]-np.median(step[0,valid])))])
        poses.append(t['qpos'][:,w])
        for i in cases:
            measures.append(dict(arm=arm,world=i,early=int(early[i]),landed=int(t['landed'][i]),jump=step[:,i].max(),
                head=speed[:,i].max(),gyro10=gyro[:10,i].max(),gyro130=gyro[:,i].max(),lost=int(lost[:,i].sum()),changed=int((actual[:,i]!=demand[:,i]).sum())))
        for j,k in enumerate(t['k']):
            special.append(dict(arm=arm,k=k,left=int(t["feet"][j,782,0]),right=int(t["feet"][j,782,1]),gyro=gyro[j,782],head_speed=t["speed"][j+1,782],dwell=t["dwell"][j,782]))
            plots.append(dict(arm=arm,k=k,jump50=np.median(step[j,initial]),speed50=np.median(speed[j,initial]),
                speed95=np.percentile(speed[j,initial],95),gyro50=np.median(gyro[j,initial]),gyro95=np.percentile(gyro[j,initial],95),
                lost=int(lost[j,initial].sum()),standing=int((t['dwell'][j,early]>=100).sum())))
            events.append(dict(arm=arm,world=w,k=k,old=prev[j,w],requested=demand[j,w],actual=actual[j,w],
                angle=t['qpos'][j+1,w,idx],speed=t['speed'][j+1,w],gyro=gyro[j,w],dual=int(not lost[j,w])))
        print(arm,'triggered',mask.sum(),'entered',initial.sum(),'landed',t['landed'][early].sum(),'of',early.sum(),
            'peak medians',*[round(float(np.median(z[:,initial].max(0))),5) for z in (step,speed,gyro[:10],gyro)],'lost',lost[:,initial].any(0).sum(),lost[:,initial].sum())
    print('example',w)
    table(OUT/'case-782.csv',special)
    table(OUT/'signals.csv',events);table(OUT/'worlds.csv',measures);table(OUT/'timing.csv',plots)
    np.savez_compressed(OUT/'poses.npz',poses=np.stack(poses))
    (OUT/'audit.json').write_text(json.dumps(dict(proof=proof,example=w),indent=2)+'\n')
if __name__=='__main__':main()
