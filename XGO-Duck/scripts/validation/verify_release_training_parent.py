"""Verify the frozen route files and exercise the recoverable get-up actor on archived observations."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort
from rsl_rl.models import MLPModel
from tensordict import TensorDict

ROOT=Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out=ROOT/'records/reports/getup-release-velocity'
    plan=json.loads((ROOT/'configs/experiments/getup_release_velocity.json').read_bytes())
    hashes={}
    for slot,info in plan['models'].items():
        hashes[slot]=digest(ROOT/info['model'])
        assert hashes[slot]==info['model_sha256']
    parent=ROOT/plan['models'][plan['common_getup_slot']]['model']
    manifest=json.loads((parent.parent/'manifest.json').read_bytes())
    run=ROOT/'records/experiments'/manifest['run_id']
    checkpoint=run/'model-final.pt'
    assert digest(checkpoint)==manifest['checkpoint_sha256']
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    actor=MLPModel(TensorDict({'actor':torch.zeros(1,61)},batch_size=[1]),{'actor':['actor']},'actor',14,
        hidden_dims=(512,256,128),activation='elu',obs_normalization=True,
        distribution_cfg=dict(class_name='GaussianDistribution',init_std=1.,std_type='scalar'))
    actor.load_state_dict(state['actor_state_dict'],strict=True);actor.eval()
    opts=ort.SessionOptions();opts.intra_op_num_threads=1
    session=ort.InferenceSession(str(parent),opts,providers=['CPUExecutionProvider'])
    with np.load(run/'export-parity.npz') as z:
        x=z['observations'];previous=z['torch_actions']
    with torch.no_grad():
        current=actor(TensorDict({'actor':torch.from_numpy(x)},batch_size=[len(x)])).numpy()
    recon=np.array([session.run(None,{session.get_inputs()[0].name:v[None]})[0][0] for v in x])
    deviation=float(np.max(np.abs(current-recon)))
    assert deviation<1e-5 and np.max(np.abs(current-previous))<1e-5
    optimizers={}
    for side in ('actor','critic'):
        opt=state[side+'_optimizer_state_dict']['state']
        assert opt and all(torch.isfinite(entry[k]).all() for entry in opt.values() for k in ('exp_avg','exp_avg_sq'))
        optimizers[side]=dict(parameters=len(opt),steps=sorted({int(entry['step']) for entry in opt.values()}))
    historical=[]
    rule=plan['left_hip']
    for data in sorted(run.parent.glob('duck-getup-supine-first-transfer-*-e3072-s5623-*/actual-release.npz')):
        record=data.parent
        with np.load(record/'actual-release.npz') as z:
            release=int(z['controls'].item());mask=z['supine'][0,:32]
        with np.load(record/'training-trace.npz') as z:
            obs=z['inputs'][release+3]
            quat=z['pre_qpos'][release,:,3:7]
        with np.load(record/'actual-release.npz') as z:
            np.testing.assert_array_equal(quat,z['quaternion'][0,:32])
        commands=np.array([session.run(None,{session.get_inputs()[0].name:v[None]})[0][0] for v in obs])
        command_gate=np.linalg.norm(commands-rule['target_raw'],axis=1)>rule['threshold']
        speed_gate=np.linalg.norm(obs[:,20:34]-rule['velocity_center'],axis=1)>rule['velocity_threshold']
        historical.append(dict(run=record.name,release=release,tracked=len(mask),actual_supine=int(mask.sum()),
            command_exposure=int((mask&command_gate).sum()),combined_exposure=int((mask&command_gate&speed_gate).sum())))
    assert len(historical)==2
    receipt=dict(run=manifest['run_id'],checkpoint_sha256=digest(checkpoint),updates=int(state['completed_updates']),
        historical_sampler_replay=historical,optimizers=optimizers,observations=len(x),max_action_error=deviation,slots=hashes)
    (out/'training-parent.json').write_text(json.dumps(receipt,indent=2))
    print('Verified',len(hashes),'model slots;',len(x),'observations;',deviation,optimizers)


if __name__=='__main__':main()
