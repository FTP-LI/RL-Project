"""Check foot contact from observable joint features. Labels never enter the distances."""
import csv, hashlib, io, json, os, sys
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/stand-foot-history'
spec=json.loads((base/'configs/experiments/stand_foot_history.json').read_bytes())
assert spec['ticks']==json.loads((base/'configs/experiments/stand_servo_resolution.json').read_bytes())['M_N']
names=spec['joint_order']
legs=[i for i,n in enumerate(names) if n.startswith(('left_','right_'))]
assert legs==[0,1,2,3,4,9,10,11,12,13]
units=2*np.pi/spec['ticks']
labels=['neither','left_only','right_only','both','unknown']

def load(stage,arms):
    folder=out.parent/stage
    meta=json.loads((folder/'receipt.json').read_bytes())
    f=folder/'states.npz'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==spec['inputs'][stage]==meta['packet_hash']
    assert meta['snapshot']['clock']==349 and len(meta['order'])==arms
    with np.load(f) as z:
        q=z['q'][:,:,:,7:][...,legs].astype(float)
        v=z['v'][:,:,:,6:][...,legs].astype(float)
        prev=z['prev'][...,legs].astype(float)
        np.testing.assert_allclose(prev[:,1:],z['received'][...,legs],atol=2e-5,rtol=0)
        flag=z['feet'].astype(int)
    assert q.shape==prev.shape==v.shape==(arms,202,10,10)
    return meta,q,v,prev,flag[...,0]+2*flag[...,1]

def features(q,v,prev,mode):
    # Entry index 52 is k401. Keep the command clock even for the delayed packets.
    t=slice(51,201) if mode=='late' else slice(52,202)
    angles=np.rint(q[:,t]/units)*units
    parts=[angles]
    if mode!='angles':parts.append(v[:,t]*spec['step_s'])
    if mode in ('history','late'):parts.append(prev[:,52:]-angles)
    return np.concatenate(parts,axis=-1)

def classify(features,votes):
    # Use one vote from each of the three closest distinct reference worlds.
    result=np.full(len(features),4,dtype=int)
    valid=np.isfinite(features).all(1)
    unanimous=(votes==votes[:,:1]).all(1)
    result[valid&unanimous]=votes[valid&unanimous,0]
    return result

def table(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    if '--write' in sys.argv:(out/name).write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert (out/name).read_text(encoding='utf8')==buf.getvalue(),name

assert spec['first']==401 and spec['last']==550 and spec['neighbors']==3
reference=load(spec['reference'],6)
query=load(spec['query'],4)
assert reference[0]['worlds']==query[0]['worlds']
ids=query[0]['worlds']
assert len(set(ids))==10
# Refuse partial packets and disagreement even when other features look similar.
np.testing.assert_array_equal(classify(np.array([[1],[np.nan],[2]]),np.array([[2,2,2],[3,3,3],[3,3,2]])),[2,4,4])
summary=[];details=[];examples=[];continuity=[];missed=[]
with np.load(out.parent/spec['query']/'states.npz') as z:
    imu=z['obs'][:,54:,:,:6].astype(float)
    q=z['q'][:,54:,:,4:6].astype(float)
    omega=z['v'][:,54:,:,3:6].astype(float)
assert imu.shape==(4,148,10,6)
g=imu[...,3:]
speed=np.linalg.norm(imu[...,:3],axis=-1)
norm=np.linalg.norm(g,axis=-1)
safe=(norm>0)&(-g[...,2]>=norm*np.cos(np.deg2rad(15.)))&(speed<=1)
# These truth channels are used exclusively in the final result comparison.
benchmark=(1-2*(q*q).sum(-1)>=np.cos(np.deg2rad(15.)))&(np.linalg.norm(omega,axis=-1)<=1)
composite=[];focus=[]
for mode in ('angles','velocity','history','late'):
    lib=features(*reference[1:4],mode)
    ask=features(*query[1:4],mode)
    assert np.isfinite(lib).all() and np.isfinite(ask).all()
    counts=np.zeros((4,5),int)
    for h,world in enumerate(ids):
        x=np.ascontiguousarray(ask[:,:,h].reshape(600,-1))
        dist=[];index=[];peers=[]
        for j,other in enumerate(ids):
            if j==h:continue
            y=np.ascontiguousarray(lib[:,:,j].reshape(900,-1))
            sq=(x*x).sum(1)[:,None]+(y*y).sum(1)-2*(x@y.T)
            near=sq.argmin(1)
            dist.append(sq[np.arange(len(x)),near])
            index.append(near)
            peers.append(j)
        pick=np.argsort(np.stack(dist,axis=1),axis=1,kind='stable')[:,:3]
        owner=np.array(peers)[pick]
        near=np.take_along_axis(np.stack(index,axis=1),pick,axis=1)
        assert (owner!=h).all()
        votes=reference[-1][near//150,near%150+52,owner]
        result=classify(x,votes)
        truth=query[-1][:,52:,h].reshape(600)
        if mode in ('history','late'):
            # Shape (run, time) prevents crossing boundaries of independent runs.
            actual=truth.reshape(4,150)
            guesses=result.reshape(4,150)==3
            triple=guesses[:,2:]&guesses[:,1:-1]&guesses[:,:-2]
            valid=triple&safe[:,:,h]
            desired=(actual[:,2:]==3)&benchmark[:,:,h]
            for typ,action in [('three',triple),('imu',valid)]:
                composite.append(dict(mode=mode,rule=typ,world=world,n=action.size,
                    true_eligible=int(desired.sum()),confirmed=int(action.sum()),
                    correct=int((action&desired).sum()),false_feet=int((action&(actual[:,2:]!=3)).sum()),
                    false_posture_only=int((action&~benchmark[:,:,h]&(actual[:,2:]==3)).sum()),
                    withheld=int((~action&desired).sum())))
            if mode=='history' and world in (297,677):
                row=0 if world==297 else 2
                for t in range(20):
                    focus.append(dict(world=world,arm=query[0]['order'][row],k=t+403,
                        truth=labels[actual[row,t+2]],predicted=labels[result.reshape(4,150)[row,t+2]],
                        triple=int(triple[row,t]),observed_rate=round(float(speed[row,t,h]),5),
                        observed_tilt=round(float(np.degrees(np.arccos(-g[row,t,h,2]/norm[row,t,h]))),4),
                        posture=int(safe[row,t,h]),combined=int(valid[row,t])))
            for rule,decision in [('single',guesses[:,2:]),('three',triple)]:
                for code in range(4):
                    mask=actual[:,2:]==code
                    continuity.append(dict(mode=mode,rule=rule,world=world,truth=labels[code],
                        total=int(mask.sum()),confirmed=int((mask&decision).sum())))
                for row,col in np.argwhere(decision&(actual[:,2:]!=3)):
                    missed.append(dict(mode=mode,rule=rule,world=world,arm=query[0]['order'][row],k=int(col)+403,
                        truth=labels[actual[row,col+2]],previous=labels[actual[row,col+1]],
                        older=labels[actual[row,col]],positive_count=int(guesses[row,col:col+3].sum())))
        matrix=np.bincount(5*truth+result,minlength=20).reshape(4,5)
        counts+=matrix
        for code,label in enumerate(labels[:4]):
            details.append(dict(mode=mode,world=world,truth=label,total=int(matrix[code].sum()),
                                **dict(zip(labels,matrix[code].tolist()))))
        if mode=='history':
            bad=np.flatnonzero(np.isin(truth,[1,2])&(result==3))
            if len(bad):
                i=bad[0]
                for j in range(3):
                    ix=int(near[i,j])
                    ref=int(owner[i,j])
                    examples.append(dict(world=world,arm=query[0]['order'][i//150],k=401+i%150,
                        truth=labels[truth[i]],predicted=labels[result[i]],neighbor=j+1,
                        peer_world=ids[ref],peer_arm=reference[0]['order'][ix//150],
                        peer_k=401+ix%150,peer_label=labels[votes[i,j]]))
    for code,label in enumerate(labels[:4]):
        summary.append(dict(mode=mode,truth=label,total=int(counts[code].sum()),
                            **dict(zip(labels,counts[code].tolist()))))
    assert counts.sum()==6000
    print(mode,'one-foot as both',counts[1:3,3].sum(),'of',counts[1:3].sum(),'both identified',counts[3,3],'of',counts[3].sum())
table('posture.csv',composite)
table('focus.csv',focus)
table('summary.csv',summary)
table('by-world.csv',details)
if examples:table('examples.csv',examples)
table('continuity.csv',continuity)
table('false-confirmations.csv',missed)
for mode in ('history','late'):
    for rule in ('single','three'):
        subset=[x for x in continuity if x['mode']==mode and x['rule']==rule]
        assert sum(x['total'] for x in subset)==5920
        print(mode,rule,[(sum(x['confirmed'] for x in subset if x['truth']==k),sum(x['total'] for x in subset if x['truth']==k)) for k in labels[:4]])
print('Checked 4 feature sets on 6000 queries each, with all same-world peers excluded')
