"""Read only the previously recorded route. Do not advance physics."""
from review_standing_transfer_repeatability import ROOT,read,verified,motor,window
import csv,hashlib,numpy as np
out=ROOT/'records/reports/rise-gate-timing'
spec=read(ROOT/'configs/experiments/rise_gate_timing.json')
name=spec['source']
node=read(ROOT/'project.json')['goal_execution'][name.replace('-','_')]
manifest=verified(ROOT/node['collection'],node['collection_sha256'])
loads=out.parent/name/'loads.csv'
assert hashlib.sha256(loads.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==spec['loads_lf_sha256']
with loads.open() as f:rows=list(csv.DictReader(f))
data=[]
for arm,b in read(manifest)['branches'].items():
    folder=manifest.parent/arm
    _,x=motor(folder,b)
    a=window(folder,b,330,430)
    with np.load(verified(folder/'endpoint-contact.npz',b['contact_sha256'])) as z:
        np.testing.assert_array_equal(z['control'],np.arange(601))
        fresh=z['fresh'][330:431,:,2:4]
    for w in sorted({int(r['world']) for r in rows if r['role']==arm}):
        data.append((arm,w,x[226:331,w,3:6].astype(float),a['qpos'][:,w,3:7].astype(float),fresh[:,w].astype(bool),a['original_feet'][:,w].astype(bool)))
np.savez_compressed(out/'signals.npz',**dict(zip(['role','world','gravity','quat','fresh','scored'],map(np.stack,zip(*data)))))
print('signals extracted',len(data))
