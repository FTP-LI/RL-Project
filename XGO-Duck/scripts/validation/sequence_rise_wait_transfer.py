"""Reconstruct eligibility *before* the command and identify changes preceding actuation."""
from pathlib import Path
import numpy as np
import csv,io,sys,json,hashlib
out=Path(__file__).resolve().parents[2]/'records/reports/rise-wait-transfer'
meta=json.loads((out/'receipt.json').read_bytes())
def emit(name,rows):
    buf=io.StringIO()
    wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    if '--write' in sys.argv:(out/name).write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert (out/name).read_text(encoding='utf8')==buf.getvalue()
with (out/'summary.csv').open() as f:
    ref={(r['tag'],r['arm']):r for r in csv.DictReader(f)}
gates=[];pairs=[]
for tag,info in meta['snapshots'].items():
    file=out/(tag+'.npz')
    assert hashlib.sha256(file.read_bytes()).hexdigest()==meta['traces'][tag]
    with np.load(file) as packet:z=dict(packet)
    t=info['clock']
    first=t-1
    k=np.arange(t,551)
    o=z['obs'];gravity=o[...,3:6].astype(float)
    norm=np.linalg.norm(gravity,axis=-1)
    assert np.all(norm>0)
    tilt=np.rad2deg(np.arccos(np.clip(-gravity[...,2]/norm,-1,1)))
    rate=np.linalg.norm(o[...,:3],axis=-1)
    gateset=dict(head=z['head'].astype(bool),foot=z['loads'][...,1:].min(-1)<.1,
                 height=z['q'][...,2]<.11916,tilt=tilt>19,gyro=rate>1)
    valid=~np.logical_or.reduce(list(gateset.values()))
    def at(mask):
        idx=np.flatnonzero(mask)
        return int(k[idx[0]]) if len(idx) else None
    for i,arm in enumerate(meta['order']):
        row=ref[tag,arm];wait=int(row['wait'])
        entry=at(valid[i]&(k>=first+wait)&(k<550))
        assert str(entry or '')==row['entry']
        for n,step in enumerate(k):
            if step>max(t+15,entry or 549):break
            blocked='+'.join(name for name,mask in gateset.items() if mask[i,n])
            phase='active' if entry and step>entry else 'entry' if step==entry else 'minimum' if step<first+wait else 'guard'
            gates.append(dict(tag=tag,arm=arm,k=step,wait=wait,phase=phase,guards=blocked,
                head=int(z['head'][i,n]),head_bw=round(float(z['loads'][i,n,0]),7),
                left_bw=round(float(z['loads'][i,n,1]),7),right_bw=round(float(z['loads'][i,n,2]),7),
                sensed_tilt=round(float(tilt[i,n]),5),sensed_rate=round(float(rate[i,n]),6),
                height_m=round(float(z['q'][i,n,2]),6)))
    for i,j in [(0,3),(1,2),(0,1),(3,2)]:
        a,b=[meta['order'][x] for x in (i,j)]
        changed=lambda field,tol:at(abs(z[field][i].astype(float)-z[field][j].astype(float)).max(-1)>tol)
        exact=changed('received',0)
        target=changed('received',2e-5)
        head=at(z['head'][i]!=z['head'][j])
        v=at(abs(z['v'][i,:,3:6]-z['v'][j,:,3:6]).max(-1)>.05)
        mode=at(z['offset'][i]!=z['offset'][j])
        pairs.append(dict(tag=tag,a=a,b=b,first_velocity_bit=changed('v',0),first_target_bit=exact,
            target_over_tol=target,head=head,rate_over_tol=v,controller=mode,
            head_before_any_target=int(head is not None and head<=(exact or 551)),
            head_before_effect=int(head is not None and head<=(target or 551)),
            entry_a=ref[tag,a]['entry'],entry_b=ref[tag,b]['entry'],
            stable_a=ref[tag,a]['stable'],stable_b=ref[tag,b]['stable']))
emit('guards.csv',gates);emit('sequence.csv',pairs)
print('Verified',len(gates),'pre-command readings and',len(pairs),'event sequences')
