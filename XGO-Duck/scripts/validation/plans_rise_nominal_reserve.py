"""Export the actual local cached plan receipts before analyzing their execution."""
import csv
from pathlib import Path
import numpy as np
import json,hashlib

root=Path(__file__).resolve().parents[2]
raw=root/'records/evaluations/rise-nominal-reserve'
out=root/'records/reports/rise-nominal-reserve'
roles=['selected-first','selected-repeat','sole-reserve']
rows=[]
with np.load(raw/roles[0]/'pivot-journal/measured-entry.npz') as z:
    ids=z['worlds']
    for i,w in enumerate(ids):
        p=raw/'sole-pairs'/f'{w}.npz'
        receipt=json.loads(p.with_suffix('.json').read_bytes())
        assert hashlib.sha256(p.read_bytes()).hexdigest()==receipt['sha256']
        with np.load(p) as f:
            np.testing.assert_array_equal(z['qpos'][i],f['pose'])
            np.testing.assert_array_equal(z['loads'][i],f['load'])
            if receipt['original']['status']=='planned':
                np.testing.assert_array_equal(f['original'],f['candidate'])
            for arm in ['original','candidate']:
                item=receipt[arm]
                path=f[arm]
                assert (item['status']=='planned')==bool(len(path))
                if len(path):
                    np.testing.assert_allclose(path[0],f['pose'],atol=1e-7,rtol=0)
                    assert np.max(np.abs(np.diff(path[:,7:],axis=0)))<=.040001
                rows.append(dict(world=w,group=arm,**item,cache_sha256=receipt['sha256']))
with (out/'plans.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    wr.writeheader()
    wr.writerows(rows)
print(len(ids),'inputs',[(r['world'],r['static_and_supported_tail'],r['tail_controls']) for r in rows if r['status']!='planned'])
