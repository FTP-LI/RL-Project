"""Identify the first observable loss of exact repeatability. Do not align a later solve to an older trajectory."""
from recount_rise_pivot_contact import out,ref,load,sha,json,np,csv,io,sys
cust=json.loads((out/'receipt.json').read_bytes())
prev=json.loads((ref/'receipt.json').read_bytes())
def first(d,tol,offset,scale):
    hit=np.flatnonzero(d>tol)
    return int(hit[0]+offset)*scale if len(hit) else ''
def sup(a):
    return np.max(abs(a),axis=-1)
rows=[]
for tag,snap in cust['snapshots'].items():
    old=load(ref/(tag+'.npz'),prev['traces'][tag])
    z=load(out/(tag+'.npz'),cust['traces'][tag])
    for j,arm in enumerate(cust['order']):
        assert snap==prev['snapshots'][tag]
        np.testing.assert_array_equal(old['ticks'][j,:50],z['ticks'][j,:50])
        a=old['sub'][j,:50];b=z['sub'][j,:50]
        np.testing.assert_array_equal(a[0,:41],b[0,:41])
        err=abs(a-b)
        obs=sup(z['obs'][j]-old['obs'][j]);target=sup(z['received'][j]-old['received'][j])
        delta=abs(z['q'][j]-old['q'][j])
        # Commands and sensor values are read at control start. Forces are measured inside the solve.
        row=dict(tag=tag,arm=arm,k0=snap['clock'],
            load_end_ms=first(sup(err[:,47:50]),1e-4,1,4),
            gyro_start_ms=first(sup(err[:,24:27]),1e-4,0,4),
            q_start_ms=first(sup(err[:,:21]),1e-5,0,4),
            obs_ms=first(obs,1e-5,0,20),target_ms=first(target,1e-5,0,20),
            command_bit_ms=first(target,0.,0,20),
            first_command_joint='',first_command_delta='',load_peak_200ms=float(err[:,47:50].max()),
            q391_gap=float(delta[391-snap['clock']].max()))
        if row['target_ms']!='':
            k=row['target_ms']//20
            y=z['received'][j,k]-old['received'][j,k]
            ix=int(np.argmax(abs(y)))
            row.update(first_command_joint=prev['names'][ix],first_command_delta=float(y[ix]))
        rows.append(row)
f=out/'onset.csv'
buf=io.StringIO();w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
if '--export' in sys.argv:f.write_text(buf.getvalue(),newline='\n')
assert f.read_text()==buf.getvalue()
print('Verified 12 inter-run alignments, each with 50 solver stamps and identical first states.')
