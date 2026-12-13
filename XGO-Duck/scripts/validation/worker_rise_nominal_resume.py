"""The plan is frozen at capture. Audit live reduction roundoff and both discrete predicates."""
from pathlib import Path
import json,hashlib
import numpy as np

def frozen_packet(args):
    model,cfg,w,pose,load,mode=args
    role=Path(model).parents[1].name
    cache=Path(model).parents[3]/'rise-nominal-reserve/sole-pairs'
    path=cache/f'{w}.npz'
    info=json.loads(path.with_suffix('.json').read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256']
    arm='candidate' if role=='sole-reserve' else 'original'
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved['pose'],pose)
        np.testing.assert_array_equal(saved['mode'],mode)
        # Only the non-associative sum of contact forces is recomputed on GPU.
        # Reuse the captured input and cached plan, never substitute a newly solved target.
        frozen=saved['load']
        np.testing.assert_array_max_ulp(load,frozen,maxulp=8)
        np.testing.assert_array_equal(load>=.01,frozen>=.01)
        assert int(np.argmin(load[1:]))==int(np.argmin(frozen[1:]))
        result=saved[arm]
    if len(result):np.testing.assert_allclose(result[0],pose,atol=1e-7,rtol=0)
    return w,result if len(result) else None,dict(info[arm],load_difference=float(abs(load-frozen).max()))
