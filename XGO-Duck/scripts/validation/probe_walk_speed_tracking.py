"""Screen a lateral-input sensitivity experiment with native recorded actor observations."""
import numpy as np
import onnxruntime as ort
from analyze_walk_speed_tracking import sources,ROOT,RAW,OUT,ROLES,digest,dump,read,table
def main():
    plan,_=sources()
    slot=plan["seven_command"]["policies"]["base"]
    path=ROOT/slot["model"]
    previous=ROOT/"records/experiments/duck_walk_backward-focus-ppo_control_s1138_20261110T092909"
    assert digest(previous/"policy.onnx")==digest(path)==slot["model_sha256"]
    assert digest(previous/"checkpoint-42.pt")==digest(ROOT/"artifacts/delivery/trained/walk-common-base.pt")
    training=read(previous/"protocol.json")
    for src in ("scripts/validation/check_walk_backward_native_rollout.py","scripts/training/walk_backward_native_rollout.py"):
        assert digest(ROOT/src)==training["source_sha256"][src]
    with np.load(previous/"onnx-probes.npz") as z:
        anchors=np.unique(z["observations"][:,49])
        np.testing.assert_allclose(anchors,[-.24,0,.24],atol=1e-6)
    opts=ort.SessionOptions();opts.intra_op_num_threads=1
    session=ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
    data=[]
    for role in ROLES:
        for k in (1125,1326,1340,2124):
            file=RAW/role/"original-a"/f"readback-{k}.npz"
            with np.load(file) as z:
                for i,name in enumerate(("strafe-left","strafe-right")):
                    ids=np.array(plan["seven_command"]["groups"][name]);ids=ids[z["mode"][ids]==2]
                    x=z["actor_input"][ids].copy()
                    def infer(y):
                        u=x.copy();u[:,49]=(-1)**i*y
                        return np.concatenate([session.run(None,{"obs":row[None]})[0] for row in u])
                    base=infer(.24)
                    assert np.max(abs(base-z["raw"][ids]))<2e-5
                    for y in (.22,.28):
                        raw=infer(y)
                        assert np.isfinite(raw).all()
                        delta=np.max(abs(raw-base),axis=1)
                        data.append(dict(role=role,command=name,k=k,magnitude=y,n=len(ids),max_abs_output=float(abs(raw).max()),
                            median_change=float(np.median(delta)),max_change=float(delta.max()),changed=int((delta>1e-5).sum())))
    table(OUT/"lateral-probe.csv",data)
    dump(OUT/"input-origin.json",dict(onnx=slot["model"],sha256=digest(path),checkpoint_sha256=digest(previous/"checkpoint-42.pt"),training=previous.relative_to(ROOT).as_posix(),
        selected_update=42,source_task="backward",onnx_probe_lateral_values=anchors.tolist(),probes_sha256=digest(previous/"onnx-probes.npz"),fresh_physics_steps=0))
    print("Changed",sum(a["changed"] for a in data),"of",sum(a["n"] for a in data),"finite probes")
if __name__=="__main__":main()
