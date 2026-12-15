"""Extract actor readings and simultaneous state from the verified 896-world archive. No rollout."""
from core_rise_first_hundred import root,checked,sha,np,json,csv
from pathlib import Path
out=root/'records/reports/rise-early-spin'
raw=root/'records/evaluations/rise-knee-batch'
meta=json.loads((raw/'collection.json').read_bytes())
with (out.parent/'rise-knee-batch/loads.csv').open() as f:records=list(csv.DictReader(f))
order=['selected-first','selected-repeat','phase-a','phase-b']
runs=[];hashes={}
for role in order:
    src=raw/role;info=meta['branches'][role]
    ids=sorted({int(r['world']) for r in records if r['role']==role})
    assert len(ids)==10
    hashes[role]=dict(commands=info['standing_sha256'],states=[])
    t=np.arange(330,411)
    tr=[]
    for c in info['chunks']:
        if c['last']<330 or c['first']>410:continue
        hashes[role]['states'].append(c['sha256'])
        with np.load(checked(src/c['file'],c['sha256'])) as z:
            np.testing.assert_array_equal(z['control'],np.arange(c['first'],c['last']+1))
            keep=np.isin(z['control'],t)
            tr.append({k:z[k][keep][:,ids] for k in ['qpos','qvel','foot_positions','foot_speed']})
    entry={k:np.concatenate([v[k] for v in tr]) for k in tr[0]}
    with np.load(checked(src/'pre-roll-standing.npz',info['standing_sha256'])) as z:
        targets=z['actual_target']
        # trace(k) is the input to action k; the previous action was k-1.
        entry.update(obs=z['actor_input'][t-100][:,ids,:34],prev=targets[t-101][:,ids],target=targets[t-100][:,ids])
    entry['worlds']=ids;runs.append(entry)
data={k:np.stack([v[k] for v in runs]) for k in runs[0]}
file=out/'batch.npz'
np.savez_compressed(file,**data)
(out/'sources.json').write_bytes((json.dumps(dict(hash=sha(file),order=order,source=hashes),indent=2)+'\n').encode())
print('Exported',data['qpos'].shape,'controls and paired readings')
