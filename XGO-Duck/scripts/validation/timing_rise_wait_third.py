"""Compare sensor readings to simulator states at the same command clock."""
from pathlib import Path
import csv,io,json,hashlib,sys
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-wait-third'
rows=[]
for folder,label in [(out.parent/'rise-wait-pair','pair'),(out,'third')]:
    meta=json.loads((folder/'receipt.json').read_bytes())
    file=folder/'677.npz'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==meta['traces']['677']
    with np.load(file) as z:
        for j,arm in enumerate(meta['order']):
            key='677-'+arm
            for i,k in enumerate(range(352,551)):
                rate=z['v'][j,i,3:6];obs=z['obs'][j,i,:3]
                lag=int(z['ages'][j,i,0])
                rows.append(dict(stage=label,arm=arm,wait=meta['arms'][key]['wait'],entry=meta['arms'][key]['entry'],
                    k=k,offset=k-meta['arms'][key]['entry'],speed=float(np.linalg.norm(rate)),sensed=float(np.linalg.norm(obs)),lag=lag,
                    x=float(rate[0]),y=float(rate[1]),z=float(rate[2]),left=float(z['loads'][j,i,1]),right=float(z['loads'][j,i,2]),
                    head=int(z['head'][j,i]),tilt=float(np.degrees(np.arccos(np.clip(1-2*(z['q'][j,i,4:6].astype(float)**2).sum(),-1,1))))))
buf=io.StringIO()
wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
if '--write' in sys.argv:(out/'timing.csv').write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert (out/'timing.csv').read_text(encoding='utf8')==buf.getvalue()
print('Verified',len(rows),'speed, gyro observation and load readings over eight 677 trials')
