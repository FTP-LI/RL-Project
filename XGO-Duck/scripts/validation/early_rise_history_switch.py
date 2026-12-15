"""Compare early yaw tracking against the recorded same-pose controls, through the first 140 ms."""
from pathlib import Path
import sys,numpy as np,csv,io,json
out=Path(__file__).resolve().parents[2]/'records/reports/rise-history-switch'
with np.load(out/'inputs.npz') as z:inp=dict(z)
with np.load(out.parent/'rise-knee-ankle-entry/excerpt.npz') as z:src=dict(z)
with (out/'axis.csv').open() as f:motion={(x['role'],int(x['world']),int(x['n'])):x for x in csv.DictReader(f)}
with (out.parent/'rise-wait-floor/worlds.csv').open() as f:roster={(x['role'],int(x['world'])):x for x in csv.DictReader(f)}
names=json.loads((out.parent/'rise-knee-ankle-entry/joints.json').read_bytes())['names']
assert names[0]=='left_hip_yaw' and names[9]=='right_hip_yaw'
rows=[]
for i,(m,w,k) in enumerate(inp['ids']):
    role=src['roles'][m];j=list(src['worlds']).index(w)
    r=roster[role,w]
    if m<2 and w in (439,677,465):
        assert r['requested']==r['actual']=='supine'
        assert int(r['terminal'])==int(w==465)
    for n in range(8):
        v=motion[role,w,n];q=src['q'][m,k+n-330,j]
        target=inp['sent'][i,n];previous=inp['prev'][i,n]
        q1=src['q'][m,k+n+1-330,j]
        line=dict(role=role,world=w,terminal=r['terminal'],k=k+n,n=n,spin=v['ref_spin'],left=v['left_bw'],right=v['right_bw'])
        for index,side in [(0,'left'),(9,'right')]:
            line.update({side+'_'+key:float(u) for key,u in dict(target=target[index],position=q[index],
                before=previous[index]-q[index],increment=target[index]-previous[index],gap=target[index]-q[index],
                moved=q1[index]-q[index],after=target[index]-q1[index]).items()})
        rows.append(line)
buf=io.StringIO();wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
wr.writeheader();wr.writerows(rows)
f=out/'early.csv'
if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert f.read_text(encoding='utf8')==buf.getvalue() and len(rows)==384
print('Verified 384 early hip measurements with both angles and the next observed response')
