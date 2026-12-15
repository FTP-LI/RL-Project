"""Replay one isolated repeat burst over every possible in-window offset, without integrating dynamics."""
import csv,io,hashlib,json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/stand-repeated-frame'
spec=json.loads((root/'configs/experiments/stand_repeated_frame.json').read_bytes())
for key,digest in spec['source'].items():
    assert hashlib.sha256((root/key).read_bytes()).hexdigest()==digest,key
cfg=json.loads((root/'configs/experiments/stand_foot_batch.json').read_bytes())
def emit(name,columns,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,columns,lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    path=out/name
    if '--write' in sys.argv:path.write_bytes(buf.getvalue().encode())
    assert path.read_text(encoding='utf-8')==buf.getvalue()
with np.load(out.parent/cfg['reference']/'states.npz') as z:
    feet=z['feet'][:,52:].transpose(2,0,1,3).reshape(9000,2).all(-1)
with np.load(out.parent/'stand-foot-batch/peers.npz') as z:
    ix=z['neighbors'];gate=z['gate'].astype(bool)
    np.testing.assert_array_equal(z['roles'],cfg['roles'])
    assert ix.shape==(6,152,896,3) and gate.shape==(6,150,896)
    assert not (z['worlds'][ix//900]==np.arange(896)[None,None,:,None]).any()
    assert np.all(np.diff(np.sort(ix//900,axis=-1),axis=-1)>0)
votes=feet[ix].all(-1)
with np.load(out.parent/cfg['query']/'conditions.npz') as z:
    np.testing.assert_array_equal(z['arms'],cfg['roles'])
    assert z['conditions'].tolist()==['tilt','speed','height','left','right','active','joint']
    flags=z['flags'][:,-150:]
    ok=(flags&27)==0
def accepted(v,g):return (v[:,:-2]&v[:,1:-1]&v[:,2:]&g).all(1)
truth=ok.all(1)
nominal=accepted(votes,gate)
np.testing.assert_array_equal(nominal,truth)
assert truth.sum()==5313
# A continuous window checks every vote at least once. Reusing an already checked sample
# can hide bad samples in the gap, but cannot introduce any new failing sample.
joint=gate&votes[:,2:]
before=votes[:,:2].all(1)
metrics=[];wrong=[];by_onset=[]
def ticks(mask):return ' '.join(map(str,401+np.flatnonzero(mask)))
for n in spec['durations']:
    profiles=[];delayed=[];wrong_fresh=[];missed=[]
    for start in range(1,151-n):
        stop=start+n
        # Use actual history before and after the interruption, including k399 and k400.
        v=votes.copy();g=gate.copy()
        v[:,2+start:2+stop]=votes[:,1+start:2+start]
        g[:,start:stop]=gate[:,start-1:start]
        held=accepted(v,g)
        direct=before&joint[:,:start].all(1)&joint[:,stop:].all(1)
        np.testing.assert_array_equal(held,direct)
        assert not np.any(truth&~held)
        bad=held&~truth
        profiles.append(bad)
        missed.append(truth&~held)
        # Synthetic packet counters, deliberately independent of the measurements:
        # a repeated value with a new packet counter is still a fresh sample.
        packet=np.arange(401,551)
        packet[start:stop]=packet[start-1]
        fresh=np.diff(packet,prepend=400)>0
        np.testing.assert_array_equal(np.flatnonzero(~fresh),np.arange(start,stop))
        streak=0
        for x in fresh:
            streak=streak+1 if x else 0
        assert streak==150-stop
        confirmed=accepted(v,g&fresh[None,:,None])
        assert not confirmed.any()
        delayed.append(truth&~confirmed)
        wrong_fresh.append(confirmed&~truth)
        by_onset.append(dict(length=n,k=401+start,count=int(bad.sum()),denominator=bad.size))
        for i,w in zip(*np.where(bad)):
            wrong.append(dict(length=n,role=cfg['roles'][i],world=w,start=401+start,end=400+stop,
                true_misses=ticks(~ok[i,:,w]),gate_misses=ticks(~gate[i,:,w]),joint_vote_misses=ticks(~votes[i,2:,w])))
    stack=np.stack(profiles)
    for i,role in enumerate([*cfg['roles'],'all']):
        x=stack[:,i] if i<6 else stack
        def count(rows):
            a=np.stack(rows)
            return int((a[:,i] if i<6 else a).sum())
        t=truth[i] if i<6 else truth
        positions=stack.shape[0];den=positions*t.size
        assert positions==150-n
        metrics.append(dict(length=n,ms=20*n,role=role,starts=positions,total=den,eligible=int(t.sum())*positions,
              ineligible=int((~t).sum())*positions,stale_false=int(x.sum()),distinct_trajectories=int(x.any(0).sum()),
              stale_missed=count(missed),known_gap_false=count(wrong_fresh),known_gap_deferred=count(delayed)))
emit('summary.csv',list(metrics[0]),metrics)
emit('affected.csv',['length','role','world','start','end','true_misses','gate_misses','joint_vote_misses'],wrong)
emit('positions.csv',list(by_onset[0]),by_onset)
print('Verified',sum(x['total'] for x in metrics if x['role']=='all'),'isolated gaps and',len(wrong),'false window confirmations')
