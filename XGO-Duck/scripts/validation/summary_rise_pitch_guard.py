"""Replay the timing decision, then locate the first disqualifying condition in the final 150 samples."""
import csv,io,json,sys
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-pitch-guard'
def read(file):return list(csv.DictReader((out/file).read_text(encoding='utf8').splitlines()))
def emit(file,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
    f=out/file
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='')
    assert f.read_text(encoding='utf8')==buf.getvalue(),file
with np.load(out/'conditions.npz') as z:
    flags=z['flags'];roles=z['arms'].tolist();names=z['conditions'].tolist()
assert names==['tilt','speed','height','left','right','active','joint']
inputs=read('loads.csv')
events=read('handoff.csv');focus=read('focus.csv');trajectory=read('motion.csv')
keys=lambda x:(x['role'],int(x['world']))
by={keys(r):r for r in events};by_focus={keys(r):r for r in focus}
rows=[];clocks=[]
for i,role in enumerate(roles):
    for w in [152,176,223,297,404,428,439,677,167,346,352,465]:
        key=(role,w);ev=by.get(key)
        control=by_focus[key]
        mask=flags[i,300:450,w]
        failed=np.flatnonzero(mask)
        stable=int(np.count_nonzero(mask==0))
        assert stable==int(control['stable_controls'])
        first=int(401+failed[0]) if len(failed) else ''
        detail={name:int(np.count_nonzero(mask&(1<<j))) for j,name in enumerate(names)}
        reasons=' '.join(name for j,name in enumerate(names) if len(failed) and mask[failed[0]]&(1<<j))
        current=[r for r in trajectory if keys(r)==key and 380<=int(r['k'])<=425]
        if current:
            assert len(current)==46
            peak=max(current,key=lambda x:float(x['speed_rad_s']))
        row=dict(role=role,world=w,eligible='',entry='',minimum='',minimum_delay='',elapsed='',extra='',peak='',peak_rate='',
                 stable=stable,first=first,reasons=reasons,**detail,complete=control['complete'])
        if current:row.update(peak=peak['k'],peak_rate=peak['speed_rad_s'])
        if ev:
            k=int(ev['eligible']);entry=int(ev['entry']);delay=int(ev['delay'])
            assert control['entry']==str(entry)
            seq={int(r['k']):r for r in inputs if keys(r)==key}
            selected=min(min(float(seq[h]['left_bw']),float(seq[h]['right_bw'])) for h in range(k-4,k+1))
            assert abs(selected-float(ev['minimum']))<1e-6
            assert delay==0 and entry==k
            assert int(seq[k]['ready']) and int(seq[entry]['ready'])
            assert not any(int(seq[h]['ready']) for h in range(k+delay,entry))
            row.update(eligible=k,entry=entry,minimum=ev['minimum'],minimum_delay=delay,elapsed=entry-k,extra=entry-k-delay)
            for h in range(k-4,entry+8):
                obs=seq[h]
                clocks.append(dict(role=role,world=w,k=h,offset=h-k,minimum_delay=delay,
                    request=obs['pitch_request'],previous=obs['pitch_pre'],target=obs['pitch_sent'],measured=obs['pitch_position'],head=obs['head_contact'],left=obs['left_bw'],right=obs['right_bw'],
                    speed=obs['observed_speed'],tilt=obs['observed_tilt'],height=obs['height_m'],
                    ready=obs['ready'],active=obs['active']))
        rows.append(row)
emit('outcomes.csv',rows);emit('clock.csv',clocks)
print('Verified',len(rows),'scene outcomes and',len(clocks),'handoff inputs including the one-step pitch comparison')
