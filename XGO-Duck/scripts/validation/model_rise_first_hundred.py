"""Only the action-history slice changes in paired ONNX calls."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core_rise_first_hundred import *
import onnxruntime as ort
f=checked(root/'artifacts/delivery/trained/walk-common-base.onnx',cfg['model'])
opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
session=ort.InferenceSession(str(f),sess_options=opts,providers=['CPUExecutionProvider'])
key=session.get_inputs()[0].name
inputs=[];results=[];ref=[]
for t,a,j,k,n,z,score in data():
    for i in range(n,n+5):
        baseline=sensed(z,i)
        if i>n:baseline[34:48]=z['policy'][i-1]
        cleared=baseline.copy();cleared[34:48]=0.
        inp=np.stack([baseline,cleared])
        outputs=np.stack([session.run(None,{key:x[None]})[0].reshape(14) for x in inp])
        inputs.append(inp);results.append(outputs);ref.append(z['policy'][i])
inputs=np.array(inputs);results=np.array(results)
err=np.max(abs(results[:,0]-ref))
print('ONNX model',ort.__version__,'max recorded action error',err)
assert err<2e-5
if '--write' in sys.argv:
    np.savez_compressed(out/'model.npz',inputs=inputs,outputs=results)
    (out/'receipt.json').write_bytes((json.dumps(dict(runtime=ort.__version__,model=cfg['model'],
          files={f:sha(out/f) for f in ['model.npz','planner.npz']},calls=len(inputs)*2,hardware_io=False),indent=2)+'\n').encode())
proof=json.loads((out/'receipt.json').read_bytes())
b=arrays(out/'model.npz',proof['files']['model.npz'])
np.testing.assert_array_equal(b['inputs'],inputs)
np.testing.assert_allclose(b['outputs'],results,atol=2e-5,rtol=0)
print('Verified',2*len(inputs),'model calls')
