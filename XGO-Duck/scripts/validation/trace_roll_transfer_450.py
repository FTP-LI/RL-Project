"""Compare whole and partial ground support at the end of the forward roll."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/roll-transfer-450'
spec=json.loads((root/'configs/experiments/roll_transfer_450.json').read_bytes())
rows=[]
for f,digest in spec['source'].items():
    assert hashlib.sha256((root/f).read_bytes()).hexdigest()==digest
    if not f.endswith('support.npz'):continue
    p=root/f
    arm=p.parents[2].name
    with np.load(p) as z,np.load(p.with_name('window.npz')) as x:
        j=np.flatnonzero(z['ids']==450).item()
        ms=z['ms']
        load=z['force'][:,450]
        counts=z['counts'][:,450]
        target=x['actual'][:,450]
        q=z['qpos'][:,j]
        v=z['qvel'][:,j]
        end=x['ground_contact'][:,450]
        angle=x['angle'][:,450]
        eff=np.minimum(angle,x['weighted'][:,450])
        for i in np.flatnonzero((ms>=621)&(ms<=921)):
            t=int(ms[i])
            k=600+(t+19)//20
            g,h,l,r=load[i].astype(float)
            if t%20==0:
                assert (counts[i+1,0]>0)==end[k-601]
                np.testing.assert_array_equal(x['qpos'][k-601,450],q[i])
            rows.append(dict(arm=arm,ms=t,k=k,ground_bw=g,head_bw=h,left_bw=l,right_bw=r,other_bw=max(0.,g-h-l-r),
             contacts=int(counts[i,0]),base_z_mm=float(q[i,2])*1000,base_vz=v[i,2],pitch_v=v[i,4],left_ankle=q[i,11],right_ankle=q[i,20],
             target_left_ankle=target[k-601,4],target_right_ankle=target[k-601,13],
             ground_end=int(end[k-601]) if t%20==0 else '',angle=angle[k-601] if t%20==0 else '',effective=eff[k-601] if t%20==0 else ''))
        print(arm,'first foot',*[ms[np.flatnonzero((ms>=621)&(load[:,a]>.01))[0]] for a in [2,3]],'last head',ms[(ms<=921)&(load[:,1]>.01)][-1],
            'empty',ms[(ms>=805)&(ms<=865)&(counts[:,0]==0)],'842',load[842-399])
with (out/'landing.csv').open('w',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
