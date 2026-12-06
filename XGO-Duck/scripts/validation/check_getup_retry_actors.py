"""Replay frozen actors on the original stalled inputs before selecting a retry controller."""
import hashlib
import json
import numpy as np
import onnxruntime as ort
from check_getup_35_transfer import ROOT, OUT, checked, save
from check_getup_rebound import FIXED, measure, read_trace


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_rebound']
    path=checked(ROOT/node['collection'],node['collection_sha256'])
    raw=json.loads(path.read_bytes());cfg=json.loads((path.parent/'protocol.json').read_bytes())
    sessions={};options=ort.SessionOptions();options.intra_op_num_threads=1
    for name in ('retained-supine-transfer','getup-supine','getup-fallback','official'):
        if name=='official':
            file=ROOT/'official_resources/xgoduck_runtime_arduino/python/xgoduck_getup.onnx'
        else:
            record=cfg['models'][name];file=checked(ROOT/record['model'],record['model_sha256'])
        sessions[name]=(ort.InferenceSession(str(file),options,providers=['CPUExecutionProvider']),hashlib.sha256(file.read_bytes()).hexdigest())
    rows=[]
    for role in ('original-first','original-repeat'):
        sub=path.parent/role;br=raw['branches'][role]
        t,end=read_trace(sub,br)
        with np.load(sub/'release-poses.npz') as z:pose=z['poses']
        with np.load(checked(sub/'pre-roll-standing.npz',br['standing_sha256'])) as z:
            inputs=z['actor_input'];outputs=z['raw']
        for r in measure(t,end):
            w=r['scene']
            if w not in FIXED or pose[w]!='supine' or (r['regain_ms'] is not None and r['regain_ms']<=600):
                continue
            ms=r['onset_ms']+600;k=ms//20
            for name,(session,digest) in sessions.items():
                actual=session.run(None,{session.get_inputs()[0].name:inputs[k,w][None]})[0].ravel()
                delta=actual-outputs[k,w]
                if name=='retained-supine-transfer':
                    np.testing.assert_allclose(delta,0,atol=2e-5)
                j=int(np.argmax(abs(delta)))
                rows.append(dict(role=role,scene=w,release_ms=ms,actor=name,sha256=digest,
                            mean_abs_raw_gap=float(abs(delta).mean()),largest_joint=cfg['walking']['joint_names'][j],
                            largest_raw_gap=float(delta[j]),neck_raw_gap=float(delta[5])))
    save('retry-actors.csv',rows)


if __name__=='__main__':
    main()
