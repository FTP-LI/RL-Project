"""Check the published development model files from a clean project checkout."""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[2]


def checked(name,expected):
    p=ROOT/name
    if hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
        raise ValueError(f'File checksum differs: {name}')
    return p


def main():
    plan=json.loads((ROOT/'artifacts/delivery/low-friction-development.json').read_bytes())
    verified={}
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    for slot,model in plan['models'].items():
        path=checked(model['onnx'],model['sha256'])
        if 'checkpoint' in model:
            checked(model['checkpoint'],model['checkpoint_sha256'])
        if model['sha256'] not in verified:
            session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
            observation,=session.get_inputs()
            shape=[v if isinstance(v,int) else 1 for v in observation.shape]
            batch=np.zeros(shape,np.float32)
            action,=session.run(None,{observation.name:batch})
            if action.shape!=(shape[0],14) or not np.isfinite(action).all():
                raise ValueError(f'Unexpected action at {slot}: {action.shape}')
            verified[model['sha256']]=(shape,list(action.shape))
        print(slot,*verified[model['sha256']])
    print(f"{len(plan['models'])} route slots, {len(verified)} distinct ONNX files verified")


if __name__=='__main__':
    main()
