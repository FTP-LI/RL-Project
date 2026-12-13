"""Reproduce standing and roll changes on every stored frame using the original sequence."""
from pathlib import Path
import sys
import numpy as np
from review_standing_transfer_repeatability import read,verified,ROOT,table
sys.path.insert(0,str(ROOT/'scripts/training'))
from roll_stand_walk_sequence import Sequence,STATE_FIELDS
STAGE='accepted-route-nominal'
OUT=ROOT/'records/reports'/STAGE
def analyze(stage,role,preview=False):
    src=ROOT/'records/evaluations'/stage
    cfg=read(src/'protocol.json')
    base=src/role
    if not preview:
        meta=read(src/'collection.json')
        chunks=meta['branches'][role]['chunks']
        paths=[verified(base/e['file'],e['sha256']) for e in chunks if e['last']>=550 and e['first']<=1100]
    else:paths=[base/f'trace-{k+1:04d}-{k+100:04d}.npz' for k in range(500,1100,100)]
    assert cfg['composition']['worlds']==896
    groups={w:k for k,ids in cfg['seven_command']['groups'].items() for w in ids}
    seq=Sequence(cfg['roll_route'])
    latch=seq.roll_latch
    peak=np.full(896,-1e6);peak_k=np.full(896,-1);best=np.zeros(896,int)
    geom=np.zeros(896);loss=np.zeros(896);off=np.zeros(896,int)
    counter=550
    for path in paths:
        with np.load(path) as z:
            frames={k:z[k] for k in (*STATE_FIELDS,'mode','roll_phase','control','roll_ready')}
        for i,k in enumerate(frames['control']):
            if k<550 or k>1100:continue
            assert k==counter;counter+=1
            if k==600:entered=frames['mode'][i]==1
            state={field:frames[field][i] for field in STATE_FIELDS}
            if k>=600:state['active']=state['active'] & entered
            seq.update(k-550,state)
            np.testing.assert_array_equal(seq.phase,frames['roll_phase'][i])
            if 600<=k<=1050:
                if k==627:gap=~state['ground_contact']
                if 624<=k<=646:off+=(~state['ground_contact']).astype(int)
                effective=np.rad2deg(np.minimum(latch.angle,latch.supported))
                mask=effective>peak
                peak[mask]=effective[mask]
                geom[mask]=np.rad2deg(latch.angle[mask])
                peak_k[mask]=int(k)
                best=np.maximum(best,latch.dwell)
                if k==1050:landed=seq.stand_at>=0
            if k==1100:ready=frames['roll_ready'][i]
    assert counter==1101
    rows=[]
    for w in range(896):
        label=('rise' if not entered[w] else 'angle' if peak[w]<330 else 'head-or-orientation' if not latch.finished[w] else
               'landing' if not landed[w] else 'return' if not ready[w] else 'ready')
        rows.append(dict(friction=cfg['composition']['foot_friction'],role=role,world=w,command=groups[w],
             entry=int(entered[w]),gap627=int(gap[w]) if entered[w] else '',off624_646=off[w] if entered[w] else '',peak_deg=round(peak[w],6) if entered[w] else '',peak_k=peak_k[w] if entered[w] else '',
             geometric_deg=round(geom[w],6) if entered[w] else '',hold_max=best[w] if entered[w] else '',
             landed=int(landed[w]),ready=int(ready[w]),stage=label))
    print(stage,role,'landed',int(landed.sum()),'ready',int(ready.sum()),[(z['world'],z['stage'],z['peak_deg'],z['hold_max']) for z in rows if z['command']=='turn-left' and z['stage']!='ready'],flush=True)
    for mask in (entered&ready,entered&~ready):print(int(mask.sum()),int(gap[mask].sum()),float(off[mask].mean()) if mask.any() else None)
    return rows
if __name__=='__main__':
    if '--preview' in sys.argv:analyze(STAGE,'selected-first',True)
    else:
        rows=[z for stage in ('online-standing-transfer',STAGE) for role in ('selected-first','selected-repeat') for z in analyze(stage,role)]
        table(OUT/'roll.csv',rows)
