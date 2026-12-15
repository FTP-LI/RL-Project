"""Line up command receipt, torque and the refreshed contacts without advancing physics."""
from pathlib import Path
import csv,io,sys,hashlib,json
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-neck-hold'
rows=[]
for mode,folder in [('tick',out.parent/'rise-neck-tick'),('hold',out)]:
    meta=json.loads((folder/'receipt.json').read_bytes())
    for tag,snap in meta['snapshots'].items():
        f=folder/(tag+'.npz')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==meta['traces'][tag]
        with np.load(f) as z:
            for j,arm in enumerate(meta['order']):
                for i in range(3):
                    # Last solve in the command interval and sensor refresh at its endpoint.
                    ang,rate,ctrl,torque=z['sub'][j,i*5+4]
                    assert ang==z['q'][j,i+1,12] and rate==z['v'][j,i+1,11]
                    start=z['received'][0,0,5]
                    rows.append(dict(mode=mode,tag=tag,arm=arm,k=snap['clock']+i,ms=20*(i+1),
                        issued_ms=20*i,requested=float(z['received'][j,i,5]),offset_from_stop=float(z['received'][j,i,5]-start),
                        torque=float(torque),angle=float(ang),rate=float(rate),pitch=float(z['v'][j,i+1,4]),
                        speed=float(np.linalg.norm(z['v'][j,i+1,3:6])),head=int(z['head'][j,i+1]),
                        head_bw=float(z['loads'][j,i+1,0]),left_bw=float(z['loads'][j,i+1,1]),right_bw=float(z['loads'][j,i+1,2])))
assert len(rows)==96
buf=io.StringIO();w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
dst=out/'response.csv'
if '--write' in sys.argv:dst.write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert dst.read_text(encoding='utf8')==buf.getvalue()
print("Verified 96 aligned commands, torques, measured velocities and refreshed loads")
