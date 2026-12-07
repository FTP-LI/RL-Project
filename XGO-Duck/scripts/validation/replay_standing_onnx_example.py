"""Replay 25 recorded handoff observations using the shipped ONNX models on CPU."""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[2]
FOLDER=ROOT/"records/reports/standing-onnx-example"


def verify(path, expected):
    with path.open("rb") as stream:
        digest=hashlib.sha256(stream.read()).hexdigest()
    if digest!=expected:
        raise ValueError(f"Checksum differs for {path.name}")


def main():
    manifest=json.loads((FOLDER/"provenance.json").read_text("utf8"))
    example=FOLDER/"scene428.npz"
    verify(example,manifest["example_sha256"])
    with np.load(example) as z:
        observations=z["observed"];source_home=z["source_home"];recorded=z["recorded_stand_targets"];steps=z["control"]
        motor=z["recorded_motor_targets"]
    assert observations.shape==(25,61) and recorded.shape==motor.shape==(25,14)
    left=manifest["joint_names"].index("left_knee")
    for key,model in manifest["models"].items():
        path=ROOT/model["path"]
        verify(path,model["sha256"])
        session=ort.InferenceSession(str(path),providers=["CPUExecutionProvider"])
        metadata=session.get_modelmeta().custom_metadata_map
        assert metadata["joint_names"].split(",")==manifest["joint_names"] and float(metadata["action_scale"])==1.
        home=np.fromstring(metadata["default_joint_pos"],sep=",",dtype=np.float32)
        assert home.shape==(14,)
        previous=np.zeros(14,np.float32)
        requests=[]
        for observed in observations:
            x=observed.copy()
            # Convert measured joint positions from recovery coordinates to this ONNX model's home.
            x[6:20]+=source_home-home
            x[34:48]=previous
            x[48:]=0.
            previous=session.run(["actions"],{"obs":x[None,:]})[0][0]
            assert previous.shape==(14,) and np.isfinite(previous).all()
            requests.append(home+previous)
        targets=np.stack(requests)
        print(f"{key}   {len(steps)} observations   first left knee request {targets[0,left]:+.5f} rad")
        if key=="stand-and-base":
            np.testing.assert_allclose(targets,recorded,atol=2e-4,rtol=0)
            print(f"Maximum absolute request error versus recorded actor: {abs(targets-recorded).max():.8f} rad")
            print(f"First recorded motor target after blending and limiting: {motor[0,left]:+.5f} rad")


if __name__=="__main__":
    main()
