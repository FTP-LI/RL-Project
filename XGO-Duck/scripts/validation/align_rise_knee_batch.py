"""Compare the spread of two repetitions with two other repetitions at both clocks."""
import numpy as np
import csv,io,json,sys
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-knee-batch'
local=out.parent/'rise-knee-phase'
def read(f):
    with f.open() as h:return list(csv.DictReader(h))
def check(f,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    if '--write' in sys.argv:f.write_bytes(buf.getvalue().encode())
    assert f.read_bytes()==buf.getvalue().encode()
snap=json.loads((local/'receipt.json').read_bytes())['snapshots']['677']
roles=['alternate-a','alternate-b','phase-a','phase-b']
entries={v['role']:int(v['entry']) for v in read(out/'step401.csv') if v['world']=='677'}
z={}
with np.load(local/'677.npz') as src:
    for role in roles[:2]:
        i=snap['order'].index(role)
        for k in range(354,411):
            j=k-snap['clock']
            z[role,k]=[float(src['v'][i,j,5]),*map(float,src['loads'][i,j,1:3])]
for v in read(out/'loads.csv'):
    if v['world']=='677' and v['role'] in roles[2:]:
        z[v['role'],int(v['k'])]=[float(v[t]) for t in ('body_z','left_bw','right_bw')]
for row in read(out/'rotation.csv'):
    r=row['role'];k=int(row['k'])
    if row['world']=='677' and r in roles:
        np.testing.assert_allclose(z[r,k],[float(row[a]) for a in ('wz','left_bw','right_bw')],atol=2e-6,rtol=0)
tracks=[];onsets=[]
for align in ['clock','entry']:
    # Use only states at or after each handoff. Axis value is offset from 401 or from true entry.
    axis=range(-46,1) if align=='clock' else range(47)
    for idx,(metric,scale) in enumerate([('wz',.1),('left_bw',.05),('right_bw',.05)]):
        gap=[]
        for t in axis:
            ks=[401+t if align=='clock' else entries[r]+t for r in roles]
            vals=[z[r,k][idx] for r,k in zip(roles,ks)]
            l,h=vals[:2],vals[2:]
            diff=max(0,min(h)-max(l))+min(0,max(h)-min(l))
            gap.append(diff)
            tracks.append(dict(align=align,metric=metric,offset=t,local_k=ks[0],batch_a_k=ks[2],batch_b_k=ks[3],
                local_a=l[0],local_b=l[1],batch_a=h[0],batch_b=h[1],gap=diff))
        for factor in (.5,1,2):
            for n in (2,3,4):
                first=next((j for j in range(len(gap)-n+1) if min(gap[j:j+n])>=scale*factor or max(gap[j:j+n])<=-scale*factor),None)
                off=axis[first] if first is not None else None
                onset=lambda r:(401 if align=='clock' else entries[r])+off if off is not None else ''
                onsets.append(dict(align=align,metric=metric,threshold=scale*factor,steps=n,offset=off,local_k=onset(roles[0]),
                    batch_a_k=onset(roles[2]),batch_b_k=onset(roles[3]),gap=gap[first] if first is not None else ''))
check(out/'aligned.csv',tracks);check(out/'onsets.csv',onsets)
print('Verified',len(tracks),'paired rows with',len(onsets),'onset checks')
