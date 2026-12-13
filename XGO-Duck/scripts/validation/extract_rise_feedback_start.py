"""Extract actual actor inputs and measured states without rerunning dynamics."""
from pathlib import Path
import json,hashlib
import numpy as np
root=Path(__file__).resolve().parents[2]
spec=json.loads((root/'configs/experiments/rise_feedback_start.json').read_bytes())
src=root/'records/evaluations/rise-nominal-resume'
out=src.with_name('rise-feedback-start')
out.mkdir(exist_ok=True)
def check(file,expected):
    assert hashlib.sha256(file.read_bytes()).hexdigest()==expected,file
    return file
for f,digest in spec['source'].items():check(root/f,digest)
meta=json.loads((src/'collection.json').read_bytes())
ids=spec['focus']+spec['reference']+spec['cross_check']
original=src.with_name('rise-nominal-reserve')
old=json.loads((original/'collection.json').read_bytes())['branches']['selected-first']
with np.load(check(original/'selected-first/trace-0101-0200.npz',old['chunks'][0]['sha256'])) as z:
    assert z['control'][74]==175
    initial=z['qpos'][74,ids]
with np.load(check(original/'selected-first/pre-roll-standing.npz',old['standing_sha256'])) as z:
    prior=z['actual_target'][74,ids]
for role in spec['roles']:
    b=meta['branches'][role]
    folder=src/role
    journal=folder/'pivot-journal'
    chunks=[]
    # Read the physical state k before sending the target k, which first moves k+1.
    for z in b['chunks']:
        if z['first']>420:break
        with np.load(check(folder/z['file'],z['sha256'])) as u:
            chunks.append({name:u[name][:,ids] for name in ['qpos','qvel','original_feet','head_contact','angular_velocity']})
    data={name:np.concatenate([part[name] for part in chunks])[75:320] for name in chunks[0]}
    with np.load(check(folder/'pre-roll-standing.npz',b['standing_sha256'])) as u:
        data.update(target=u['actual_target'][76:321,ids],obs=u['actor_input'][76:321,ids])
    with np.load(check(journal/'measured-entry.npz',b['measured-entry.npz'])) as z:
        for i,w in enumerate(ids):
            j=np.flatnonzero(z['worlds']==w).item()
            np.testing.assert_array_equal(z['qpos'][j],initial[i])
            np.testing.assert_array_equal(z['previous'][j],prior[i])
    audit=json.loads(check(journal/'measured-selection.json',b['measured-selection.json']).read_bytes())
    for w in ids:
        receipt=next(r for r in audit if r['world']==w)
        if 'path_sha256' not in receipt:continue
        with np.load(check(journal/f'measured-path-{w}.npz',receipt['path_sha256'])) as z:
            data[f'path{w}']=z['planned_qpos']
    with np.load(check(folder/'endpoint-contact.npz',b['contact_sha256'])) as u:
        data['contact']=u['constraint_points'][176:421,ids]
        np.testing.assert_array_equal(data['contact'][:,:,1]>0,data['head_contact'])
    np.savez_compressed(out/(role+'.npz'),worlds=ids,k=np.arange(176,421),**data)
    print(role,data['qpos'].shape,data['contact'].shape)
