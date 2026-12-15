"""Separate the sent increment from torque, angle, load and the terminal score."""
import csv,json,io,sys,hashlib,numpy as np
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-neck-hold'
def save(name,rows):
    buf=io.StringIO();w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    if '--write' in sys.argv:(out/name).write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert (out/name).read_text(encoding='utf8')==buf.getvalue()
meta=json.loads((out/'receipt.json').read_bytes())
with (out/'summary.csv').open() as f:scores={(r['tag'],r['arm']):r for r in csv.DictReader(f)}
sub=[];effect=[];events=[]
for tag,snap in meta['snapshots'].items():
    start=snap['clock']
    src=out/(tag+'.npz')
    assert hashlib.sha256(src.read_bytes()).hexdigest()==meta['traces'][tag]
    with np.load(src) as z:
        for j,arm in enumerate(meta['order']):
            for n,(angle,rate,ctrl,torque) in enumerate(z['sub'][j]):
                sub.append(dict(tag=tag,arm=arm,ms=(n+1)*4,k=start+n//5,requested=float(z['received'][j,n//5,5]),
                      angle=float(angle),rate=float(rate),ctrl=float(ctrl),torque=float(torque)))
            for t in range(12):
                events.append(dict(tag=tag,arm=arm,k=start+t,ms=20*t,head=int(z['head'][j,t]),head_bw=float(z['loads'][j,t,0]),
                   left_bw=float(z['loads'][j,t,1]),right_bw=float(z['loads'][j,t,2]),angle=float(z['q'][j,t,12]),
                   speed=float(np.linalg.norm(z['v'][j,t,3:6])),entry=int(z['offset'][j,t]==0)))
        for a,b in [(0,1),(3,2)]:
            ref,trial=[scores[tag,meta['order'][k]] for k in (a,b)]
            diff=z['sub'][b]-z['sub'][a]
            applied=float(z['received'][b,0,5]-z['received'][a,0,5])
            assert bool(int(trial['trigger']))==(abs(applied)>2e-5)
            def first_free(j):
                u=np.flatnonzero(~z['head'][j].astype(bool))
                return int(u[0]+start) if len(u) else None
            def first_gap(j,t):
                u=np.flatnonzero(abs(diff[:,j])>t)
                return int(4*(u[0]+1)) if len(u) else None
            effect.append(dict(tag=tag,rep=ref['arm'][-1],trigger=trial['trigger'],delta_target=applied,
                torque_gap_ms=first_gap(3,1e-5),angle_gap_ms=first_gap(0,1e-5),
                delta_angle20=diff[4,0],delta_angle40=diff[9,0],delta_angle60=diff[14,0],
                old_head20=float(z['loads'][a,1,0]),new_head20=float(z['loads'][b,1,0]),
                old_head40=float(z['loads'][a,2,0]),new_head40=float(z['loads'][b,2,0]),
                old_head60=float(z['loads'][a,3,0]),new_head60=float(z['loads'][b,3,0]),old_free=first_free(a),new_free=first_free(b),old_entry=ref['entry'],new_entry=trial['entry'],
                old_stable=ref['stable'],new_stable=trial['stable']))
save('neck.csv',sub);save('contact.csv',events);save('pairs.csv',effect)
assert len(effect)==8 and len(sub)==240
print('Verified 240 substeps, 192 handoff records and eight matched comparisons')
