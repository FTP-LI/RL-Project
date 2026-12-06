"""Restore the four development checkpoints and check each export on recorded inputs."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
from tensordict import TensorDict
from verify_delivery_checkpoint_restore import ROOT,rsl_model,restore,verify
from check_low_friction_delivery import checked

def main():
    manifest=json.loads((ROOT/'artifacts/delivery/low-friction-development.json').read_bytes())
    out=ROOT/'records/reports/roll-entry-knee-pulse'
    results={}
    options=ort.SessionOptions();options.intra_op_num_threads=1
    torch.set_num_threads(1)
    with np.load(out/'export-observations.npz') as obs,torch.no_grad():
        for name,item in manifest['models'].items():
            if 'checkpoint' not in item or item['onnx'] in results:continue
            ck=checked(item['checkpoint'],item['checkpoint_sha256'])
            restored=verify(ck,item['checkpoint_sha256'])
            state=torch.load(ck,map_location='cpu',weights_only=True)['actor_state_dict']
            actor,_=rsl_model(state,'actor');restore(actor,state)
            onnx=ort.InferenceSession(str(checked(item['onnx'],item['sha256'])),options,providers=['CPUExecutionProvider'])
            phase='roll' if name=='trained-solved-load-roll' else 'release'
            x=obs[phase];expected=actor(TensorDict({'actor':torch.as_tensor(x)},batch_size=[len(x)])).numpy()
            field=onnx.get_inputs()[0].name
            actual=np.concatenate([onnx.run(None,{field:v[None]})[0] for v in x],axis=0)
            error=float(np.max(np.abs(actual-expected)))
            assert actual.shape==expected.shape==(64,14)
            np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-5)
            results[item['onnx']]=dict(checkpoint=restored,onnx_sha256=item['sha256'],observations=phase,count=len(x),maximum_abs_error=error)
            print(name,error,flush=True)
    assert len(results)==4
    (out/'development-export-check.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()
