"""Distinguish the last solved head impulse from the state sampled before the next command."""
from recount_rise_pivot_contact import out,json,load,np,io,csv,sys
early=out.parent/'rise-load-timing'
with (out.parent/'rise-contact-phase/head.csv').open() as f:
    geom={(r['arm'],int(r['end_ms'])):r for r in csv.DictReader(f) if r['tag']=='297'}
meta=json.loads((early/'receipt.json').read_bytes())
z=load(early/'297.npz',meta['traces']['297'])
snap=meta['snapshots']['297']
assert snap['clock']==347
rows=[];starts=[]
for arm in ('legacy-a','legacy-b'):
    j=snap['order'].index(arm)
    entry=int(np.flatnonzero(z['offset'][j]==0)[0])+347
    starts.append(entry)
    for t in range(25):
        ms=(t+1)*4;g=geom[arm,ms];i=(t+1)//5
        load0=z['sub'][j,t,47]
        assert abs(float(g['head_bw'])-load0)<1e-7
        assert z['ticks'][j,t]==int(g['k'])
        boundary=ms%20==0
        if boundary and i+347<=entry:
            # Check all the readiness predicates used by the stored controller.
            o=z['obs'][j,i];norm=np.linalg.norm(o[3:6])
            ready=(not z['head'][j,i] and z['loads'][j,i,1:].min()>=.1 and z['q'][j,i,2]>=.11916
                and norm>0 and -o[5]>=norm*np.cos(np.deg2rad(19)) and np.linalg.norm(o[:3])<=1)
            assert bool(ready)==(347+i==entry)
        rows.append(dict(arm=arm,entry=entry,k=g['k'],end_ms=ms,before_um=g['before_um'],after_um=g['after_um'],
           solve_bw=g['head_bw'],next_control=347+i if boundary else '',
           next_head_flag=int(z['head'][j,i]) if boundary else '',
           next_bw=round(float(z['loads'][j,i,0]),8) if boundary else '',
           next_standing=int(z['offset'][j,i]>=0) if boundary else ''))
assert starts==[349,352]
np.testing.assert_array_equal(z['sub'][2,0,:41],z['sub'][3,0,:41])
assert np.max(abs(z['received'][2,:2]-z['received'][3,:2]))<2e-5
a=z['sub'][2,:10,47]>0;b=z['sub'][3,:10,47]>0
assert np.flatnonzero(a!=b).tolist()==[9]
buf=io.StringIO();w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
file=out/'handoff.csv'
if '--export' in sys.argv:file.write_text(buf.getvalue(),newline='\n')
assert file.read_text()==buf.getvalue()
print('Verified 50 historical head readings with first contact disagreement in the solve ending at 40 ms.')
