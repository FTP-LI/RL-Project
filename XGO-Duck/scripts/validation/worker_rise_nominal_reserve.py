"""Compute the baseline once per unique input, then retry only incomplete paths."""
from pathlib import Path
import hashlib
import json
import numpy as np
import mujoco
from unittest.mock import patch


def paired_plan(args):
    model_path,cfg,w,pose,load,mode=args
    folder=Path(model_path)
    role=folder.parents[1].name
    roles=cfg['standing_pair']['roles']
    cache=folder.parents[2]/'sole-pairs'
    cache.mkdir(exist_ok=True)
    f=cache/f'{w}.npz'
    receipt=cache/f'{w}.json'
    if role==roles[0]:
        import plan_measured_getup_path as live
        from compare_rise_tail_balance import sole_reserve
        model=mujoco.MjModel.from_binary_path(model_path)
        path,base=live.plan(model,cfg,pose,load,mode)
        new,change=path,base
        if base['status']=='path-check-incomplete':
            with patch.object(live,'limit_trunk_angle',sole_reserve):
                new,change=live.plan(model,cfg,pose,load,mode)
        assert not f.exists()
        empty=np.empty((0,model.nq))
        np.savez_compressed(f,pose=pose,load=load,mode=mode,
            original=empty if path is None else path,candidate=empty if new is None else new)
        receipt.write_text(json.dumps(dict(original=base,candidate=change,sha256=hashlib.sha256(f.read_bytes()).hexdigest())))
    pick='candidate' if role==roles[-1] else 'original'
    info=json.loads(receipt.read_bytes())
    assert hashlib.sha256(f.read_bytes()).hexdigest()==info['sha256']
    with np.load(f) as z:
        for key,x in [('pose',pose),('load',load),('mode',mode)]:
            np.testing.assert_array_equal(z[key],x)
        path=z[pick]
    if len(path):
        np.testing.assert_allclose(path[0],pose,rtol=0,atol=1e-7)
    return w,path if len(path) else None,info[pick]
