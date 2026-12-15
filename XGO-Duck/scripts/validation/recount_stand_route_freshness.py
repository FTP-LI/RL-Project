"""Recount fixed windows and post-gap windows. Pure offline, no model or controller."""
from pathlib import Path
import csv, hashlib, io, json,sys
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/stand-route-freshness'
spec=json.loads((root/'configs/experiments/stand_route_freshness.json').read_bytes())
def emit(name,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,rows[0],lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    path=out/(name+'.csv')
    if '--write' in sys.argv:path.write_bytes(buf.getvalue().encode())
    assert path.read_text(encoding='utf-8')==buf.getvalue()
def windows(series):
    cs=np.vstack((np.zeros((1,896),dtype=int),(~series).cumsum(0)))
    return cs[150:]==cs[:-150]
def holds(fresh,i,n):
    # Earlier and later good samples all count, including the previous packet.
    return fresh[:i].all(0)&fresh[i+n:].all(0)
def recount():
    cfg=json.loads((root/'configs/experiments/stand_foot_batch.json').read_bytes())
    ref=out.parent/cfg['reference']/'states.npz'
    assert hashlib.sha256(ref.read_bytes()).hexdigest()==cfg['ref_sha']
    with np.load(ref) as z:feet=z['feet'][:,52:].transpose(2,0,1,3).reshape(9000,2).all(-1)
    nominal=[];rows=[];summaries=[];errors=[];frames=[]
    for role in spec['roles']:
        with np.load(out/(role+'.npz')) as z:
            ix=z['neighbors'];gate=z['gate'];bits=z['flags'];truth=bits==15
            assert ix.shape==(202,896,3) and gate.shape==truth.shape==(200,896)
            assert not (z['worlds'][ix//900]==np.arange(896)[None,None,:,None]).any()
            assert np.all(np.diff(np.sort(ix//900,axis=-1),axis=-1)>0)
        votes=feet[ix].all(-1)
        judge=gate&votes[:-2]&votes[1:-1]&votes[2:]
        ok=windows(truth); pred=windows(judge)
        orig=ok[0];on=pred[0]
        nominal.append(dict(role=role,reference=orig.sum(),estimated=on.sum(),false_positive=(on&~orig).sum(),miss=(orig&~on).sum()))
        # Window at index j ends at 550+j. 51 means no window within observed data.
        good=np.where(pred,np.arange(51)[:,None],51)
        nxt=np.minimum.accumulate(good[::-1],axis=0)[::-1]
        for source in ['imu','joint','whole']:
            for n in [1,2,3]:
                start=len(rows)
                for i in range(1,151-n):
                    # Every vote from 399..550 must pass. Repeating the preceding
                    # packet therefore just removes the missing terms from the AND.
                    a=holds(gate[:150],i,n) if source!='joint' else gate[:150].all(0)
                    b=holds(votes[:152],i+2,n) if source!='imu' else votes[:152].all(0)
                    held=a&b
                    if i in (1,25,150-n):
                        gg=gate[:150].copy();vv=votes[:152].copy()
                        if source!='joint':gg[i:i+n]=gg[i-1]
                        if source!='imu':vv[i+2:i+2+n]=vv[i+1]
                        np.testing.assert_array_equal(held,(gg&vv[:-2]&vv[1:-1]&vv[2:]).all(0))
                    # Ideal known gap. No transport-level sequence penalty is assumed.
                    first=i+n+(2 if source!='imu' else 0)
                    j=nxt[first] if first<=50 else np.full(896,51)
                    found=j<=50
                    valid=found&ok[np.minimum(j,50),np.arange(896)]
                    for kind,mask in [("hold",held&~orig),("reset",found&~valid)]:
                        for w in np.flatnonzero(mask):
                            end=550 if kind=="hold" else 550+j[w]
                            bad=401+np.flatnonzero(~truth[end-550:end-400,w])[0]+(end-550)
                            errors.append(dict(role=role,source=source,length=n,step=401+i,method=kind,world=w,end=end,first_bad=bad))
                    rows.append(dict(role=role,source=source,length=n,step=401+i,hold_fp=(held&~orig).sum(),
                        hold_miss=(~held&orig).sum(),hold_added=(held&~on).sum(),
                        fresh_by600=found.sum(),new_window_fp=(found&~valid).sum(),
                        original_valid_again=(orig&valid).sum(),pending=(~found).sum(),
                        min_ms=int(20*j.min()) if found.any() else '',max_ms=int(20*j[found].max()) if found.any() else ''))
                part=rows[start:]
                def total(k):return sum(x[k] for x in part)
                live=[x for x in part if x['fresh_by600']]
                summaries.append(dict(role=role,source=source,length=n,positions=len(part),trials=len(part)*896,
                    **{k:total(k) for k in ['hold_fp','hold_miss','hold_added','fresh_by600','new_window_fp','original_valid_again','pending']},
                    last_feasible=live[-1]['step'],min_ms=min(x['min_ms'] for x in live),max_ms=max(x['max_ms'] for x in live)))
        for w in sorted({x['world'] for x in errors if x['role']==role}):
            for k in range(200):
                frames.append(dict(role=role,world=w,step=k+401,valid=int(truth[k,w]),imu=int(gate[k,w]),vote=int(votes[k+2,w]),judge=int(judge[k,w]),truth_bits=int(bits[k,w])))
    emit('errors',errors);emit('examples',frames)
    emit('nominal',nominal);emit('positions',rows);emit('bursts',summaries)
    print('Original window:',nominal,'tested',sum(x['trials'] for x in summaries))
if __name__=='__main__':recount()
