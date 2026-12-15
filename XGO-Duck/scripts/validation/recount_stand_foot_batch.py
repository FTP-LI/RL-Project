"""Recheck votes and hold windows from exported indices and the independent scoring mask."""
import numpy as np, csv, io, json, hashlib, sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
cfg=json.loads((root/'configs/experiments/stand_foot_batch.json').read_bytes())
out=root/'records/reports/stand-foot-batch'
def save(name,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    p=out/name
    if '--write' in sys.argv:p.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert p.read_text(encoding='utf8')==buf.getvalue()
ref=out.parent/cfg['reference']
assert hashlib.sha256((ref/'states.npz').read_bytes()).hexdigest()==cfg['ref_sha']
with np.load(ref/'states.npz') as z:
    book=z['feet'][:,52:].transpose(2,0,1,3).reshape(9000,2).all(-1)
with np.load(out/'peers.npz') as z:
    owners=z['worlds']
    ix=z['neighbors']
    gate=z['gate']
    np.testing.assert_array_equal(z['roles'],cfg['roles'])
    np.testing.assert_array_equal(owners,json.loads((ref/'receipt.json').read_bytes())['worlds'])
assert ix.shape==(6,152,896,3) and gate.shape==(6,150,896)
assert ix.max()<9000 and np.all(np.diff(np.sort(ix//900,axis=-1),axis=-1)>0)
assert not (owners[ix//900]==np.arange(896)[None,None,:,None]).any()
with np.load(out.parent/cfg['query']/'conditions.npz') as z:
    np.testing.assert_array_equal(z['arms'],cfg['roles'])
    assert z['conditions'].tolist()==['tilt','speed','height','left','right','active','joint']
    flags=z['flags'][:,-150:]
truth=(flags&24)==0
pose=(flags&3)==0
eligible=truth&pose
voted=book[ix].all(-1)
three=voted[:,2:]&voted[:,1:-1]&voted[:,:-2]
metrics=[];examples=[];missed=[]
for rule,result in [('single',voted[:,2:]),('three',three),('combined',three&gate)]:
    for i,role in enumerate(cfg['roles']):
        a=result[i];both=truth[i];desired=eligible[i]
        held=a.all(0);wanted=desired.all(0)
        single=np.isin(flags[i]&24,[8,16])
        metrics.append(dict(role=role,rule=rule,steps=a.size,one=int(single.sum()),
            one_as_both=int((a&single).sum()),neither_as_both=int((a&((flags[i]&24)==24)).sum()),
            both=int(both.sum()),both_confirmed=int((a&both).sum()),true_eligible=int(desired.sum()),
            confirmed=int(a.sum()),correct=int((a&desired).sum()),false_posture_only=int((a&both&~pose[i]).sum()),
            withheld=int((~a&desired).sum()),eligible_windows=int(wanted.sum()),confirmed_windows=int(held.sum()),
            wrong_windows=int((held&~wanted).sum()),missed_windows=int((~held&wanted).sum()),
            full_score_windows=int((flags[i]==0).all(0).sum()),
            extra_full_score_misses=int((held&(flags[i]!=0).any(0)).sum())))
        if rule=='combined':
            for t,h in np.argwhere(~a&desired):
                missed.append(dict(role=role,world=h,k=t+401,three=int(three[i,t,h]),imu=int(gate[i,t,h])))
            for t,h in np.argwhere(a&~desired):
                examples.append(dict(role=role,world=h,k=t+401,left=int((flags[i,t,h]&8)==0),
                    right=int((flags[i,t,h]&16)==0),tilt_ok=int((flags[i,t,h]&1)==0),
                    speed_ok=int((flags[i,t,h]&2)==0),window=int(held[h])))
save('summary.csv',metrics)
if missed:save('withheld.csv',missed)
if examples:save('errors.csv',examples)
for rule in ['single','three','combined']:
    group=[v for v in metrics if v['rule']==rule]
    print(rule,[(k,sum(r[k] for r in group)) for k in ['one_as_both','neither_as_both','false_posture_only','wrong_windows','missed_windows']])
print('Verified',int(flags.size),'contact and posture samples and',int(flags.shape[0]*896),'windows')
