"""Compare every shipped learned actor with its ONNX export on shared recorded observations."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
from torch.nn import functional as F


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_pair(checkpoint,net,batch,options):
    x=torch.from_numpy(batch)
    actor=torch.load(checkpoint,weights_only=False,map_location="cpu")["actor_state_dict"]
    # The trained RSL-RL normalizer uses std + 0.01; hidden layers use ELU.
    t=(x-actor["obs_normalizer._mean"])/(actor["obs_normalizer._std"]+0.01)
    for layer in (0,2,4,6):
        t=F.linear(t,actor[f"mlp.{layer}.weight"],actor[f"mlp.{layer}.bias"])
        if layer<6:
            t=F.elu(t)
    session=ort.InferenceSession(str(net),sess_options=options,providers=["CPUExecutionProvider"])
    actual=np.concatenate([session.run(None,{session.get_inputs()[0].name:v[None,:]})[0] for v in batch])
    assert actual.shape==t.shape==(len(batch),14) and np.isfinite(actual).all()
    delta=np.abs(actual-t.numpy())
    np.testing.assert_allclose(actual,t.numpy(),atol=1e-5,rtol=1e-5)
    return delta


def main(extract=False):
    root=Path.cwd()
    folder=root/"artifacts/delivery"
    report=root/"records/reports/delivery-file-check"
    samples=report/"actor-input-example.npz"
    if extract:
        src=root/"records/evaluations/getup-pitch-hold-development"
        info=json.loads((src/"collection.json").read_bytes())
        branch="predictive-pitch"
        capture=src/branch/"pre-roll-standing.npz"
        assert sha(capture)==info["branches"][branch]["standing_sha256"]
        steps=np.array([175,370,383,399,401,405,450,549])
        worlds=np.array([152,176,223,297,404,428,439,677])
        with np.load(capture) as z:
            obs=z["actor_input"][steps[:,None]-100,worlds[None,:]]
        assert obs.shape==(len(steps),len(worlds),61)
        np.savez_compressed(samples,obs=obs,steps=steps,worlds=worlds,source_sha256=sha(capture))
    with np.load(samples) as z:
        batch=z["obs"].reshape(-1,61)
    torch.set_num_threads(1)
    options=ort.SessionOptions()
    options.intra_op_num_threads=options.inter_op_num_threads=1
    index=json.loads((folder/"key-models.json").read_bytes())
    expected={m["file"]:m["sha256"] for m in index["models"]}
    rows=[]
    for name in sorted(expected):
        if not name.endswith(".pt"):
            continue
        checkpoint=folder/name
        net=checkpoint.with_suffix(".onnx")
        assert sha(checkpoint)==expected[name] and sha(net)==expected[net.relative_to(folder).as_posix()]
        delta=compare_pair(checkpoint,net,batch,options)
        rows.append(dict(checkpoint=name,checkpoint_sha256=sha(checkpoint),onnx_sha256=sha(net),
                         observations=len(batch),max_abs_difference=float(delta.max()),mean_abs_difference=float(delta.mean())))
    assert len(rows)==8
    (report/"paired-export-check.json").write_text(json.dumps(dict(sample_sha256=sha(samples),pairs=rows),indent=2))
    print(len(rows),"pairs;",len(batch),"observations each; peak",max(r["max_abs_difference"] for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--extract",action="store_true",help="Extract the shared observations from the full local trajectory")
    main(p.parse_args().extract)
