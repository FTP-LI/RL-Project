"""Check both clocks on each recorded state up to the first differing decision."""
from pathlib import Path
import csv,sys,io,hashlib,json
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-knee-feedback'
old=out.parent/'rise-knee-phase'
home=np.asarray(json.loads((root/'configs/experiments/rise_knee_feedback.json').read_bytes())['home'],np.float32)
def emit(name,rows):
    buf=io.StringIO()
    wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');wr.writeheader()
    for x in rows:wr.writerow({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in x.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_bytes(buf.getvalue().encode())
    assert f.read_text(encoding='utf8')==buf.getvalue()
def load(d,meta,t):
    f=d/(t+'.npz')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==meta['traces'][t]
    with np.load(f) as z:return dict(z)
def onset(x,start,eps):
    hit=np.flatnonzero(np.max(np.abs(x),axis=-1)>eps)
    return int(hit[0])+start if len(hit) else ''
def cross():
    tests=[];brief=[];disp=[]
    previous=json.loads((old/'receipt.json').read_bytes());latest=json.loads((out/'receipt.json').read_bytes())
    assert previous['worlds']==latest['worlds'] and previous['order']==latest['order']
    for t,s in latest['snapshots'].items():
        assert s==previous['snapshots'][t]
        ref=load(old,previous,t);cur=load(out,latest,t)
        for f in ['q','v','prev','obs','loads','head','feet','ages']:
            np.testing.assert_array_equal(ref['initial_'+f],cur['initial_'+f])
        for j,a in enumerate(latest['order']):
            k=s['clock']
            rec=dict(tag=t,arm=a)
            for key in ['q','v','received','head','loads']:
                diff=cur[key][j].astype(float)-ref[key][j].astype(float)
                rec[key]=onset(diff.reshape(len(diff),-1),k,2e-5 if key!='head' else 0)
            rec['old_entry']=previous['arms'][t+'-'+a]['entry'];rec['new_entry']=latest['arms'][t+'-'+a]['entry']
            disp.append(rec)
            if not a.startswith('alternate'):continue
            for d,z,meta in [('target',ref,previous),('sensor',cur,latest)]:
                info=meta['arms'][t+'-'+a]
                chosen=info['entry'];assert chosen is not None
                mismatch=None;first=chosen
                for step in range(k,chosen+1):
                    i=step-k
                    q=z['q'][j,i];o=z['obs'][j,i].astype(float);p=z['prev'][j,i]
                    sense=np.rad2deg(np.abs(o[[9,18]]+home[[3,12]]).mean())
                    target=np.rad2deg(np.abs(p[[3,12]].astype(float)).mean())
                    physical=bool(not z['head'][j,i] and z['loads'][j,i,1:].min()>=.10 and q[2]>=.11916 and
                        np.linalg.norm(o[:3])<=1 and -o[5]>=np.linalg.norm(o[3:6])*np.cos(np.deg2rad(19)))
                    enabled=info['applied'] and step<k+10
                    t_ok=physical and (not enabled or target>=36)
                    s_ok=physical and (not enabled or sense>=38)
                    assert (t_ok if d=='target' else s_ok)==(step==chosen)
                    tests.append(dict(tag=t,arm=a,source=d,k=step,head=int(z['head'][j,i]),protection=int(physical),waiting_rule=int(enabled),
                        target_deg=target,feedback_deg=sense,target_entry=int(t_ok),feedback_entry=int(s_ok)))
                    if t_ok!=s_ok:
                        mismatch=step
                        break # The alternative state beyond this instant is unknown.
                brief.append(dict(tag=t,arm=a,source=d,applied=int(info['applied']),actual_entry=chosen,
                    first_disagreement=mismatch or '',tested_until=mismatch or chosen))
    emit('decision-paths',tests);emit('paired-admission',brief);emit('cross-run',disp)
    print('Verified same-state gate comparisons on',len(brief),'candidate paths. Differences',sum(bool(x['first_disagreement']) for x in brief))
if __name__=='__main__':cross()
