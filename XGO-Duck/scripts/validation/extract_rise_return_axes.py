"""Slice three original worlds. Retain measured loads only where the original solver recorded them."""
from pathlib import Path
import numpy as np,hashlib,json,csv
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-return-axes'
cfg=json.loads((base/'configs/experiments/rise_return_axes.json').read_bytes())
raw=base/'records/evaluations'
def checked(f,h):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h,f
    return f
worlds=cfg['worlds']
samples=[]
for stage in cfg['stages']:
    c=json.loads(checked(raw/stage/'collection.json',cfg['digests'][stage]).read_bytes())
    assert not c['learning_updates'] and c['actual_slide_friction']==1
    for role in cfg['branches']:
        f=raw/stage/role;meta=c['branches'][role]
        chunks=[]
        for part in meta['chunks']:
            if part['last']<330 or part['first']>430:continue
            with np.load(checked(f/part['file'],part['sha256'])) as z:
                j=np.where((z['control']>=330)&(z['control']<=430))[0]
                chunks.append({n:z[n][j[:,None],worlds] for n in ['qpos','qvel','angular_velocity','original_feet']})
        a={n:np.concatenate([x[n] for x in chunks]) for n in chunks[0]}
        with np.load(checked(f/'pre-roll-standing.npz',meta['standing_sha256'])) as z:
            a['actual']=z['actual_target'][229:331,worlds]
            a['obs']=z['actor_input'][230:331,worlds,:6]
        a['loads']=np.full((101,len(worlds),3),np.nan)
        if 'support.json' in meta:
            log=json.loads(checked(f/'pivot-journal/support.json',meta['support.json']).read_bytes())
            assert [x['k'] for x in log['loads']]==list(range(330,431))
            for i,x in enumerate(log['loads']):
                for j,wd in enumerate(worlds):
                    rec=log['traces'][str(wd)][i]
                    assert rec['k']==x['k']
                    a['loads'][i,j]=x['loads'][x['ids'].index(wd)]
                    np.testing.assert_array_equal(a['loads'][i,j,1:],rec['feet'])
                    np.testing.assert_allclose(a['actual'][i+1,j],rec['sent'],atol=2e-5,rtol=0)
                    np.testing.assert_allclose(a['actual'][i,j],rec['previous'],atol=2e-5,rtol=0)
        samples.append(a)
    print('Extracted',stage,flush=True)
np.savez_compressed(out/'paths.npz',**{n:np.stack([x[n] for x in samples]) for n in a})
