"""Local response of the single outgoing command. Compare both repeats to the matched control."""
import csv,sys,io
sys.argv.append('--pair')
from geometry_rise_contact_phase import data,ref,keys,states,reconstruct,np,out,src
H,L,R=reconstruct()
def emit(name,rows):
    buf=io.StringIO();w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader()
    for r in rows:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue(),f
points=[];study=[];windows=[]
for tag,z in data.items():
    snap=ref['snapshots'][tag];start=snap['clock']
    for j,arm in enumerate(snap['order']):
        key=tag+'-'+arm;i=keys.index(key)
        records=[]
        for u,s in enumerate(z['sub'][j]):
            t=int(z['ticks'][j,u]);a,b=L[i,u];h,w=H[i,u]
            vals=dict(tag=tag,arm=arm,k=t,end_ms=20*(t-start)+4*(1+u%5),
                target=z['received'][j,t-start,3],torque=s[51],v=s[55],knee=s[54],left=s[48],right=s[49],head=s[47],
                gap_left_um=b[0]*1e6,foot_v=b[1]*1e3,knee_v=b[7]*1e3,ankle_v=b[8]*1e3,
                before_head_um=h[0]*1e6,gap_head_um=w[0]*1e6,head_v=w[1]*1e3,rise=w[2]*1e3,rotation=w[3]*1e3,neck=w[4]*1e3,
                head_joints=w[5:8].sum()*1e3)
            records.append(vals)
        points+=records
        first=records[:50]
        for end in [20,40,100,140,200]:
            group=first[:end//4]
            last=group[-1]
            windows.append(dict(tag=tag,arm=arm,end_ms=end,torque_impulse=.004*sum(float(r['torque']) for r in group),
                head_positive_ms=4*sum(int(r['head']>0) for r in group),
                head_integral_ms=4*sum(float(r['head']) for r in group),
                left_integral_ms=4*sum(float(r['left']) for r in group),
                right_integral_ms=4*sum(float(r['right']) for r in group),
                **{x:last[x] for x in ('v','knee','foot_v','knee_v','ankle_v','gap_head_um','head_v','rise','rotation','neck','head_joints')}))
    for trial in 'ab':
        fields=['torque_impulse','head_positive_ms','head_integral_ms','left_integral_ms','right_integral_ms','v','knee','foot_v','knee_v','ankle_v','gap_head_um','head_v','rise','rotation','neck','head_joints']
        for ms in [20,40,100,140,200]:
            vals={r['arm']:r for r in windows if r['tag']==tag and r['end_ms']==ms}
            a,b=[vals[u+'-'+trial] for u in ('original','alternate')]
            study.append(dict(tag=tag,trial=trial,end_ms=ms,**{x:float(b[x])-float(a[x]) for x in fields}))
emit('point',points);emit('windows',windows);emit('effect',study)
print('Verified',len(points),'solver samples and',len(study),'matched time windows.')
