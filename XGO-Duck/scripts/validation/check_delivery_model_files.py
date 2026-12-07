"""Verify the packaged registry using CPU-only inference and inspect saved optimizer state."""
from pathlib import Path
import hashlib
import json
import numpy as np
import onnxruntime as ort
import torch


def main():
    root = Path(__file__).resolve().parents[2]
    folder = root / "artifacts/delivery"
    registry = folder / "key-models.json"
    manifest = json.loads(registry.read_bytes())
    rows = []
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    for item in manifest["models"]:
        path = folder / item["file"]
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        assert len(data) == item["bytes"] and digest == item["sha256"], path
        row = dict(file=item["file"], sha256=digest, bytes=len(data))
        if path.suffix == ".onnx":
            net = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])
            inputs = {}
            for tensor in net.get_inputs():
                shape = [n if isinstance(n,int) else 1 for n in tensor.shape]
                inputs[tensor.name] = np.zeros(shape, dtype=np.float32)
            values = net.run(None, inputs)
            assert all(np.isfinite(x).all() for x in values)
            row.update(inputs={k:list(x.shape) for k,x in inputs.items()}, outputs=[list(x.shape) for x in values])
        else:
            assert path.suffix == ".pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            row.update(keys=list(checkpoint), optimizers={k:len(v["state"]) for k,v in checkpoint.items()
                       if "optim" in k and isinstance(v, dict) and "state" in v})
        rows.append(row)
    report = root/"records/reports/delivery-file-check"
    report.mkdir(exist_ok=True, parents=True)
    (report/"verified.json").write_text(json.dumps(dict(registry_sha256=hashlib.sha256(registry.read_bytes()).hexdigest(),
                 protocol="Registry bytes, zero-input CPU inference, checkpoint dictionary inspection",models=rows),indent=2))
    print("Verified",len(rows),"files", flush=True)


if __name__ == "__main__":
    main()
