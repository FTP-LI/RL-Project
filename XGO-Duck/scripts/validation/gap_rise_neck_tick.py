"""Average the 24 orders of replacing position, orientation, neck and remaining joints."""
import csv,sys,io,itertools,numpy as np
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-neck-tick'
with np.load(out/'mesh.npz') as z:data=dict(z)
assert data['poses'].shape==(384,21)
gap=data['z']*1.e6+np.array([np.min(data['points']@axis)*1.e6 for axis in data['up']])
ix=0;rows=[]
for tag in ['297-low','297-high','439','677']:
    with np.load(out/(tag+'.npz')) as z:
        for group,(a,b) in enumerate([(0,1),(3,2)]):
            for t in range(3):
                src=z['q'][a,t];dest=z['q'][b,t]
                gaps=gap[ix:ix+16]
                for mask in range(16):
                    assert data['index'][ix].tolist()==[tag,str(group),str(t),str(mask)]
                    key=np.array([1]*3+[2]*4+[8]*5+[4]+[8]*8)
                    np.testing.assert_array_equal(data['poses'][ix],np.where((mask&key)>0,dest,src))
                    ix+=1
                sums=np.zeros(4)
                for perm in itertools.permutations(range(4)):
                    m=0
                    for j in perm:
                        v=m|(1<<j)
                        sums[j]+=gaps[v]-gaps[m]
                        m=v
                sums/=24.
                assert abs(sums.sum()-(gaps[-1]-gaps[0]))<1e-7
                if t==0:assert np.all(sums==0)
                rows.append(dict(tag=tag,rep='ab'[group],ms=t*20,old_gap_um=round(gaps[0],5),
                    new_gap_um=round(gaps[-1],5),difference_um=round(gaps[-1]-gaps[0],5),
                    **dict(zip(['base_um','rotation_um','neck_um','others_um'],np.round(sums,5))),
                    old_head=int(z['head'][a,t]),new_head=int(z['head'][b,t])))
buf=io.StringIO();wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
wr.writeheader();wr.writerows(rows)
if '--write' in sys.argv:(out/'geometry.csv').write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert (out/'geometry.csv').read_text(encoding='utf8')==buf.getvalue()
print('Verified 384 poses and 24 clearance decompositions with all 24 orders')
