"""Match each low-friction simulation policy to its archived tensors without using hardware."""
from pathlib import Path
import json,hashlib
import torch
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

ROOT=Path(__file__).resolve().parents[2]
def read(name):return json.loads((ROOT/name).read_bytes())
def verified(name,h):
    p=ROOT/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h,name
    return p

def main():
    torch.set_num_threads(1)
    d=read("artifacts/delivery/low-friction-development.json")
    nominal=read("artifacts/delivery/nominal-continuous-simulation.json")["policy_roles"]
    walking=read("artifacts/delivery/walking-simulation.json")
    plan=read("configs/experiments/standing_transfer_independent.json")
    dev=read("configs/experiments/online_standing_transfer.json")
    assert plan["models"]==dev["models"] and plan["live_getup"]==dev["live_getup"]
    assert plan["environment"]["seed"]==2247 and dev["environment"]["seed"]==1257
    assert plan["live_getup"]["controller"]=="neck-release"
    assert d["seven_command_routes"]==walking["route_by_command"]
    assert set(plan["cross_comparison"]["roll_by_role"].values())=={d["roll_slot"]}
    assert set(plan["getup_weight_comparison"]["model_by_role"].values())=={d["supine_slot"]}
    assert plan["walking"]["joint_names"]==walking["joint_names"]
    for slot,key in [("stand-and-base","base"),("forward-official","official"),("turn-right","ppo-candidate")]:
        assert d["models"][slot]["sha256"]==walking["models"][key]["files"]["onnx"]["sha256"]
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    options.log_severity_level=3
    seen={}
    for slot,m in d["models"].items():
        sha=m["sha256"]
        assert plan["models"][slot]["model_sha256"]==sha
        path=verified(m["onnx"],sha)
        if sha in seen:
            assert m["checkpoint_sha256"]==seen[sha]["checkpoint"]
            seen[sha]["slots"].append(slot)
            continue
        net=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
        assert net.get_modelmeta().custom_metadata_map["joint_names"].split(",")==walking["joint_names"]
        assert net.get_inputs()[0].shape==[1,61] and net.get_outputs()[0].shape==[1,14]
        graph=onnx.load(path)
        onnx.checker.check_model(graph)
        arrays={v.name:numpy_helper.to_array(v) for v in graph.graph.initializer}
        probes=np.random.default_rng(1271).normal(0,.02,(32,61)).astype("f")
        probes[0]=0
        y=np.concatenate([net.run(None,{net.get_inputs()[0].name:v[None]})[0] for v in probes])
        assert np.isfinite(y).all()
        rec=seen[sha]=dict(onnx=m["onnx"],slots=[slot],action_width=y.shape[1],probes=len(y),joint_order_verified=True)
        if slot in ("forward-official","official-forward-roll"):
            rec["origin"]="official"
            continue
        if "checkpoint" in m:
            f,h=m["checkpoint"],m["checkpoint_sha256"]
        else:
            assert nominal[slot]["onnx"]["sha256"]==sha
            ck=nominal[slot]["recoverable_checkpoint"]
            f,h=ck["path"],ck["sha256"]
        data=torch.load(verified(f,h),weights_only=True,map_location="cpu")
        actor=data["actor_state_dict"]
        keys=[k for k in actor if k.startswith("mlp.")]
        assert len(keys)==8
        for k in keys+["obs_normalizer._mean"]:np.testing.assert_array_equal(actor[k].numpy(),arrays[k])
        scale=arrays[next(k for k in arrays if k.startswith("onnx::Div"))]
        eps=scale-actor["obs_normalizer._std"].numpy()
        assert eps.min()>=-1e-6 and eps.max()<.02
        np.testing.assert_allclose(eps,eps.mean(),atol=1e-5)
        x=(torch.from_numpy(probes)-actor["obs_normalizer._mean"])/torch.tensor(scale)
        for i in (0,2,4,6):
            x=torch.nn.functional.linear(x,actor[f"mlp.{i}.weight"],actor[f"mlp.{i}.bias"])
            if i<6:x=torch.nn.functional.elu(x)
        np.testing.assert_allclose(x.numpy(),y,atol=2e-5,rtol=2e-5)
        optim={k:len(v["state"]) for k,v in data.items() if "optimizer" in k}
        assert optim and min(optim.values())>0 and data["critic_state_dict"]
        rec.update(origin="trained",checkpoint_path=f,checkpoint=h,optimizers=optim,iteration=data.get("completed_updates",data.get("iter")),
                   max_absolute_action_error=float(abs(x.numpy()-y).max()))
        print(slot,rec["iteration"],rec["max_absolute_action_error"])
    dest=ROOT/"records/reports/standing-transfer-independent/model-review.json"
    dest.write_text(json.dumps(dict(scope="CPU file and tensor check, no physical I/O",routes=d["seven_command_routes"],
        supine_slot=d["supine_slot"],roll_slot=d["roll_slot"],models=seen),indent=2))
    print("CHECKED",len(seen),"unique models")
if __name__=="__main__":main()
