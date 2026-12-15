"""Audit interrupted records separately. Their recorder did not reach its final meter check."""
from verify_rise_spin_steps import *
import verify_rise_spin_steps as v
if '--export' in sys.argv:
    v.raw=raw/'interrupted'
    audit=json.loads((v.raw/'progress.json').read_bytes())
    assert audit['elapsed_controls']==776 and list(audit['arms'])==order[:4]
    data=[v.export(a,audit['arms'][a]) for a in order[:4]]
    names=['q','v','feet','sub','start_q','start_v','start_received']
    f=out/'interrupted.npz'
    np.savez_compressed(f,**{n:np.stack([r[n] for r in data]) for n in names})
    audit.update(trace=sha(f),meter_checked=False)
    (out/'interrupted.json').write_bytes((json.dumps(audit,indent=2)+'\n').encode())
audit=json.loads((out/'interrupted.json').read_bytes())
u=arrays(out/'interrupted.npz',audit['trace'])
assert audit['branch']==m['branch'] and not audit['meter_checked']
rows=[]
for n in ['start_q','start_v','start_received']:np.testing.assert_array_equal(u[n],z[n][:4])
for j,key in enumerate(order[:4]):
    assert audit['arms'][key]['restore']==m['branch']['proof']
    q=u['q'][j];v=u['v'][j];tr=u['sub'][j]
    np.testing.assert_array_equal(tr[::5,:21],q[:70])
    np.testing.assert_array_equal(tr[4::5,62:82],v[1:71])
    error=abs(tr[:,82:85].astype(float).sum(1)*7.8263068741960105-tr[:,87]).max()
    tests=scores(q,v,u['feet'][j])
    rows.append(dict(arm=key,stable=int(np.logical_and.reduce(list(tests.values()))[-150:].sum()),
                max_force_error=error,meter_checked=0,included=0))
common.emit('interrupted',rows)
print('Verified interrupted data separately:',[r['stable'] for r in rows])
