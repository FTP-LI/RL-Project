"""Separate genuine rescues from preservation, untriggered controls and losses."""
from pathlib import Path
import csv,io,hashlib,json,sys
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-entry-ankle'
meta=json.loads((out/'receipt.json').read_bytes())
with (out/'summary.csv').open() as f:scores={(r['tag'],r['arm']):r for r in csv.DictReader(f)}
with (out.parent/'rise-wait-floor/worlds.csv').open() as f:fixed={int(r['world']) for r in csv.DictReader(f) if int(r['fixed'])}
assert fixed=={152,176,223,297,404,428,439,677}
evidence=[];effects=[];gains=[];lost=[];triggered=[]
for tag,snap in meta['snapshots'].items():
    f=out/(tag+'.npz')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==meta['traces'][tag]
    with np.load(f) as z:
        rescued=[];preserved=[];miss=[];trig=[]
        for a,b in [(0,1),(3,2)]:
            r,s=[scores[tag,meta['order'][j]] for j in [a,b]]
            rep=s['arm'][-1]
            old,new=int(r['stable']),int(s['stable'])
            applied=bool(int(s['trigger']))
            assert applied==bool(abs(z['received'][b,0,13]-z['received'][a,0,13])>2e-5)
            if old==150 and new<150:lost.append(tag+'-'+rep)
            trig.append(applied);rescued.append(applied and old<150 and new==150)
            preserved.append(old==new==150);miss.append(new<150)
            change=z['sub'][b]-z['sub'][a]
            def first(col,threshold):
                hit=np.flatnonzero(np.abs(change[:,col])>threshold)
                return int(hit[0]+1)*4 if hit.size else None
            def avg(j):return float(z['loads'][j,1:6,2].mean())
            def early(j):
                mags=np.linalg.norm(z['v'][j,:51,3:6],axis=1)
                return float(mags.max())
            def angle(j):return float(z['q'][j,1,19]-z['q'][j,0,19])
            effects.append(dict(tag=tag,rep=rep,trigger=int(applied),old=old,new=new,ankle_ctrl_ms=first(5,1e-5),
                knee_angle_ms=first(0,1e-5),old_dknee=angle(a),new_dknee=angle(b),
                old_right20=float(z['loads'][a,1,2]),new_right20=float(z['loads'][b,1,2]),
                old_mean20_100=avg(a),new_mean20_100=avg(b),old_peak_first_s=early(a),new_peak_first_s=early(b),
                old_k401=float(np.linalg.norm(z['v'][a,401-snap['clock'],3:6])),
                new_k401=float(np.linalg.norm(z['v'][b,401-snap['clock'],3:6]))))
        if all(trig):triggered.append(int(tag))
        if all(rescued) and int(tag) in fixed:gains.append(int(tag))
        evidence.append(dict(world=int(tag),fixed=int(tag) in fixed,entry=snap['clock'],trigger=all(trig),
            rescued_both=all(rescued),preserved_both=all(preserved),both_passed=not any(miss)))
decision=dict(scope='local',applied=sorted(triggered),gains=sorted(gains),lost=sorted(lost),per_world=evidence,
    eligible_for_full_recheck=bool(len(gains)>=2 and not lost),formal_gate_scored=False,learning_updates=0,hardware_io=False)
buf=io.StringIO();w=csv.DictWriter(buf,list(effects[0]),lineterminator='\n')
w.writeheader();w.writerows(effects)
for key,text in [('effects.csv',buf.getvalue()),('decision.json',json.dumps(decision,indent=2)+'\n')]:
    p=out/key
    if '--write' in sys.argv:p.write_text(text,encoding='utf8',newline='\n')
    assert p.read_text(encoding='utf8')==text
print('Verified 8 pairs. Actual interventions:',sorted(triggered),'fixed double rescues:',gains,'lost:',lost)
