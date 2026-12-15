"""Rebuild the generalized constraint force by contact from the saved rows."""
from pathlib import Path
import csv,sys,io
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-motor-replay'
rows=[]
for i in range(1,13):
    with np.load(out/f'repeat-{i}.npz') as z:
        for n in range(10):
            t=f'post{n}_'
            mat=z[t+'row_J'].astype(float)
            force=z[t+'row_force'].astype(float)
            residual=float(abs(mat.T@force-z[t+'qfrc_constraint']).max())
            assert residual<1e-5
            geom=z[t+'geom']
            assert set(geom[:,0])=={0} and set(geom[:,1])<={12,20,30}
            add=z[t+'efc_address']
            assert add.shape==(len(geom),4) and np.all(add>=0)
            assert sorted(add.ravel())==np.flatnonzero(z[t+'row_type']==6).tolist()
            row=dict(run=i,from_ms=4*n,to_ms=4*(n+1),max_residual=residual)
            for gid,key in [(12,'sole12'),(20,'head'),(30,'sole30')]:
                ix=add[geom[:,1]==gid].ravel()
                f=mat[ix].T@force[ix]
                row[key+'_n']=len(ix)//4
                row[key+'_N']=round(float(f[2]),7)
                row[key+'_pitch_Nm']=round(float(f[4]),8)
            v=z[t+'qvel'][3:6]
            row.update(wx=float(v[0]),wy=float(v[1]),wz=float(v[2]))
            rows.append(row)
buf=io.StringIO()
wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
if '--write' in sys.argv:(out/'loads.csv').write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert (out/'loads.csv').read_text(encoding='utf8')==buf.getvalue()
print('Verified 120 contact force decompositions, maximum component residual',max(r['max_residual'] for r in rows))
