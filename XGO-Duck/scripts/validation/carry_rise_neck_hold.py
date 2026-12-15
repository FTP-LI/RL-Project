"""Recompute the lower-stop condition using the previous real target and the plan clock."""
from pathlib import Path
import numpy as np
import csv,io,sys,json,hashlib
out=Path(__file__).resolve().parents[2]/'records/reports/rise-neck-hold'
clock=json.loads((out/'clocks.json').read_bytes())
rows=[];pairs=[]
for label,folder in [('tick',out.parent/'rise-neck-tick'),('hold',out)]:
    receipt=json.loads((folder/'receipt.json').read_bytes())
    lo,hi=np.array(receipt['limits'][5],np.float32)
    assert receipt['names'][5]=='neck_pitch'
    for tag,spec in clock.items():
        assert spec['source']==receipt['snapshots'][tag]['memory_sha256']
        assert spec['clock']==spec['step']+spec['advance']>=400
        src=folder/(tag+'.npz')
        assert hashlib.sha256(src.read_bytes()).hexdigest()==receipt['traces'][tag]
        with np.load(src) as z:
            for j,arm in enumerate(receipt['order']):
                first=spec['first_lift']
                for i,goal in enumerate(spec['neck_path']):
                    if z['offset'][j,i]>=0:break
                    k=spec['step']+i
                    prev=z['prev'][j,i,5]
                    # Before handoff the neck receives the path alone. Leg integral and
                    # ankle brake do not touch this coordinate. Match the original float32 slew.
                    raw=prev+np.clip(np.clip(np.float32(goal),lo,hi)-prev,-.04,.04)
                    at_stop=bool(prev<=lo+1e-5)
                    delay=False
                    if at_stop and raw>prev+1e-5:
                        if first is None:first=k
                        delay=k-first<8
                    expected=prev if delay else raw
                    assert abs(expected-z['base_neck'][j,i])<5e-7
                    actual=z['received'][j,i,5]
                    if i>0:assert abs(expected-actual)<1e-6
                    rows.append(dict(mode=label,tag=tag,arm=arm,k=k,ms=20*i,clock=spec['clock']+i,
                        prev=float(prev),at_lower=int(at_stop),planned=goal,limited=float(raw),first_lift=first,
                        delayed=int(delay),before_override=float(expected),received=float(actual),angle=float(z['q'][j,i,12])))
                assert i>=1
            for a,b in [(0,1),(3,2)]:
                delta=z['received'][b,:2,5]-z['received'][a,:2,5]
                assert (delta[0]>0)==(tag!='677')
                assert z['offset'][a,1]<0 and z['offset'][b,1]<0
                # Reconstruct the second command with only the previous neck target reverted.
                start=spec['step']
                alt=next(r for r in rows if r['mode']==label and r['tag']==tag and r['arm']==receipt['order'][b] and r['ms']==20)
                ori=next(r for r in rows if r['mode']==label and r['tag']==tag and r['arm']==receipt['order'][a] and r['ms']==20)
                assert ori['delayed']==1 and alt['delayed']==int(tag=='677')
                original_prev=np.float32(ori['prev'])
                clipped=original_prev+np.clip(np.clip(np.float32(alt['planned']),lo,hi)-original_prev,-.04,.04)
                first=alt['first_lift'] if alt['first_lift'] is not None else start+1
                assert original_prev<=lo+1e-5 and clipped>original_prev+1e-5 and start+1-first<8
                assert abs(ori['received']-original_prev)<1e-6
                if tag!='677':
                    expected=min(float(alt['planned'])-float(ori['prev']),float(delta[0])+.04)
                    assert abs(delta[1]-expected)<1e-6
                pairs.append(dict(mode=label,tag=tag,rep=receipt['order'][a][-1],k=start,first_delta=float(delta[0]),
                    second_delta=float(delta[1]),old_wait=ori['delayed'],new_wait=alt['delayed'],
                    old_angle_ref=ori['received'],new_angle_ref=alt['received'],previous_only=float(original_prev)))
assert len(pairs)==16
for filename,data in [('path.csv',rows),('carry.csv',pairs)]:
    buf=io.StringIO();w=csv.DictWriter(buf,list(data[0]),lineterminator='\n')
    w.writeheader();w.writerows(data)
    f=out/filename
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
print('Verified',len(rows),'pre-handoff targets and',len(pairs),'second-command reconstructions')
