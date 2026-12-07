"""Express the published runtime walking actor's absolute joint requests in the common standing frame."""
import hashlib
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch

ROOT=Path(__file__).resolve().parents[2]


class RuntimeForwardReference:
    def __init__(self, names, common_home):
        path=ROOT/"artifacts/delivery/official/xgoduck_walk.onnx"
        assert hashlib.sha256(path.read_bytes()).hexdigest()=="57cdebf36e7fa23116270dec96f013a6a64511f37311d322443f5297bdc3d6db"
        options=ort.SessionOptions();options.intra_op_num_threads=1
        self.network=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
        self.input=self.network.get_inputs()[0].name
        meta=self.network.get_modelmeta().custom_metadata_map
        assert meta["joint_names"].split(",")==names and float(meta["action_scale"])==1.
        self.offset=np.asarray(common_home,np.float32)-np.fromstring(meta["default_joint_pos"],sep=",",dtype=np.float32)

    def __call__(self,batch):
        x=batch["actor"].detach().cpu().numpy().copy()
        x[:,6:20]+=self.offset
        x[:,34:48]+=self.offset
        raw=self.network.run(None,{self.input:x})[0]
        return torch.from_numpy(raw-self.offset)
