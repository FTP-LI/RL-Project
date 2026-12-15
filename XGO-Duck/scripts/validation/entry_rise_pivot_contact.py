"""Compare the first half second of actual standing control, aligned on actual entry."""
from recount_rise_pivot_contact import out,load,json,np,csv,io,sys
rows=[];signals=[]
for stage in ['rise-load-timing','rise-contact-pair','rise-pivot-contact']:
    path=out.parent/stage
    meta=json.loads((path/'receipt.json').read_bytes())
    with (path/('scores.csv' if path==out else 'summary.csv')).open() as f:
        scores={(r['tag'],r['arm']):int(r['stable']) for r in csv.DictReader(f)}
    for tag in ['297','677','439']:
        snap=meta['snapshots'][tag]
        z=load(path/(tag+'.npz'),meta['traces'][tag])
        for j,role in enumerate(snap['order']):
            if stage=='rise-load-timing':
                ix=int(np.flatnonzero(z['offset'][j]==0)[0])
                assert np.array_equal(z['offset'][j,ix:ix+25],np.arange(25))
            else:
                ix=meta['arms'][tag+'-'+role]['entry']-snap['clock']
            t=np.arange(ix,ix+25);entry=snap['clock']+ix
            u=z['received'][j,t].astype(float)
            delta=u-z['prev'][j,t];err=u-z['q'][j,t,7:]
            full=np.abs(delta)>=.04-2e-6
            assert abs(delta).max()<=.040002
            vel=z['v'][j,t,6:]
            pk=np.linalg.norm(z['v'][j,t,3:6],axis=1)
            names=['L_yaw','L_roll','L_pitch','L_knee','L_ankle','neck','head_pitch','head_yaw','head_roll','R_yaw','R_roll','R_pitch','R_knee','R_ankle']
            key=dict(tag=tag,source=stage,arm=role,entry=entry,stable=scores[tag,role])
            rows.append(dict(**key,total=int(full.sum()),legs=int(full[:,[0,1,2,3,4,9,10,11,12,13]].sum()),
                speed_peak=round(float(pk.max()),6),**dict(zip(names,full.sum(0)))))
            for i in range(25):
                signals.append(dict(**key,age=i,k=entry+i,leg_count=int(full[i,:5].sum()+full[i,9:].sum()),L_pitch_delta=round(delta[i,2],7),
                    L_pitch_error=round(err[i,2],7),L_pitch_vel=round(float(vel[i,2]),7),
                    left=round(float(z['loads'][j,t[i],1]),6),right=round(float(z['loads'][j,t[i],2]),6),
                    speed=round(float(pk[i]),6)))
assert len(rows)==42 and len(signals)==1050
for name,data in [('entry',rows),('entry_steps',signals)]:
    f=out/(name+'.csv')
    buf=io.StringIO();wr=csv.DictWriter(buf,list(data[0]),lineterminator='\n');wr.writeheader();wr.writerows(data)
    if '--export' in sys.argv:f.write_text(buf.getvalue(),newline='\n')
    assert f.read_text()==buf.getvalue()
print('Checked 42 actual handoffs, 1050 aligned commands, 14 joints per command.')
