"""Verify every registered low-friction simulation slot and compare its learned export to its checkpoint."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
from verify_packaged_actor_exports import compare_pair,sha


def main():
    root=Path.cwd()
    report=root/"records/reports/delivery-file-check"
    index=root/"artifacts/delivery/low-friction-development.json"
    slots=json.loads(index.read_bytes())
    protocol=root/"configs/experiments/getup_pitch_hold_development.json"
    frozen=json.loads(protocol.read_bytes())
    assert set(frozen["models"])==set(slots["models"])
    packaged=json.loads((root/"artifacts/delivery/key-models.json").read_bytes())
    hashes={item["file"]:item["sha256"] for item in packaged["models"]}
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    torch.set_num_threads(1)
    with np.load(report/"actor-input-example.npz") as z:
        batch=z["obs"].reshape(-1,61)
    rows={}
    for slot,model in slots["models"].items():
        net=root/model["onnx"]
        assert sha(net)==model["sha256"]==frozen["models"][slot]["model_sha256"]
        src=root/frozen["models"][slot]["model"]
        assert sha(src)==sha(net)
        row=dict(onnx=model["onnx"],sha256=sha(net))
        if "checkpoint" in model:
            checkpoint=root/model["checkpoint"]
            expected=model["checkpoint_sha256"]
        elif net.parent.name=="official":
            session=ort.InferenceSession(str(net),sess_options=opts,providers=["CPUExecutionProvider"])
            values=np.concatenate([session.run(None,{session.get_inputs()[0].name:v[None,:]})[0] for v in batch])
            assert values.shape==(len(batch),14) and np.isfinite(values).all()
            row["official_inference_observations"]=len(batch)
            rows[slot]=row
            continue
        else:
            checkpoint=net.with_suffix(".pt")
            expected=hashes[checkpoint.relative_to(root/"artifacts/delivery").as_posix()]
        assert sha(checkpoint)==expected
        delta=compare_pair(checkpoint,net,batch,opts)
        row.update(checkpoint=checkpoint.relative_to(root).as_posix(),checkpoint_sha256=expected,
                   observations=len(batch),max_abs_difference=float(delta.max()))
        rows[slot]=row
    result=dict(route_index_sha256=sha(index),protocol_sha256=sha(protocol),models=rows,
                commands=slots["seven_command_routes"],supine_slot=slots["supine_slot"],roll_slot=slots["roll_slot"])
    (report/"low-friction-slot-check.json").write_text(json.dumps(result,indent=2))
    print("Verified",len(rows),"slots",len({r["sha256"] for r in rows.values()}),"distinct ONNX files; largest learned output difference",
          max(r.get("max_abs_difference",0) for r in rows.values()))


if __name__=="__main__":
    main()
