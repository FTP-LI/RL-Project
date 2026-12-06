"""Verify equal-budget continuation, exported actions and held-out exposure-group errors."""
import hashlib
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from check_getup_35_transfer import ROOT,checked
from verify_delivery_checkpoint_restore import verify

REPORT=ROOT/'records/reports/getup-release-guidance'
STAGE='getup-pivot-stand-entry'


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    spec=read(REPORT/'protocol.json')
    parent=read(ROOT/'records/reports/getup-release-velocity/training-parent.json')
    source=ROOT/'records/experiments/getup-release-training-preview'/STAGE/'training-inputs.npz'
    with np.load(checked(source,spec['inputs_sha256'])) as z:
        x=z['observations'];eligible=z['eligible'];mean=z['mean'];supine=z['actual_pose']=='supine'
    plan=read(ROOT/'configs/experiments/getup_pivot_stand_entry.json')
    target=np.array(plan['left_hip']['target_raw']);legs=np.array([n.startswith(('left_','right_')) for n in plan['walking']['joint_names']])
    options=ort.SessionOptions();options.intra_op_num_threads=1
    def infer(path):
        s=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
        # The exported actor has a fixed one-world input.
        y=np.vstack([s.run(None,{s.get_inputs()[0].name:obs[None]})[0] for obs in x])
        assert y.shape==(len(x),14) and np.isfinite(y).all()
        return y
    slot=plan['models'][plan['common_getup_slot']]
    baseline=infer(checked(ROOT/slot['model'],slot['model_sha256']))
    np.testing.assert_allclose(baseline,mean,atol=3e-5,rtol=1e-5)
    rows={};matches=[]
    for role,run in spec['runs'].items():
        result=read(REPORT/(role+'.json'));folder=ROOT/'records/experiments'/run
        matches.append(read(folder/'matched-state.json'))
        assert result['updates']==17 and result['controls']==408
        metrics=[json.loads(row) for row in (folder/'learning-metrics.jsonl').read_text().splitlines()]
        assert [r['update'] for r in metrics]==list(range(1,18))
        model=checked(ROOT/'artifacts'/run/'policy.onnx',result['onnx_sha256']);y=infer(model)
        checkpoint=checked(folder/'model-final.pt',result['checkpoint_sha256'])
        restored=verify(checkpoint,result['checkpoint_sha256']);assert restored['completed_updates']==17
        clip,=[c for c in read(folder/'clips.json') if c['full_action']];file=folder/clip['file']
        assert clip['frames']==201 and clip['episode_times_seconds'][-1]==8
        np.testing.assert_allclose(y[:,~legs],baseline[:,~legs],rtol=0,atol=3e-5)
        stats={}
        for label,mask in [('guidance_inputs',eligible),('other_supine',supine&~eligible),('other_postures',~supine)]:
            stats[label]=dict(n=int(mask.sum()),target_leg_rms_rad=float(np.mean((y[mask][:,legs]-target[legs])**2)**.5),
                parent_leg_rms_rad=float(np.mean((baseline[mask][:,legs]-target[legs])**2)**.5),
                change_from_parent_rms_rad=float(np.mean((y[mask]-baseline[mask])**2)**.5))
        rows[role]=dict(run=run,updates=len(metrics),transitions=3072*408,checkpoint_sha256=sha(checkpoint),onnx_sha256=sha(model),
            video=clip['file'],video_sha256=sha(file),groups=stats,final_sample_stable=metrics[-1]['stable'])
    assert matches[0]==matches[1]
    receipt=dict(matched_start=True,parent_checkpoint=parent['checkpoint_sha256'],input_source=spec['inputs_sha256'],arms=rows,
        scope='Training-observation fit; physical effects require same-release evaluation.')
    (REPORT/'training-verification.json').write_text(json.dumps(receipt,indent=2));print(rows)


if __name__=='__main__':main()
