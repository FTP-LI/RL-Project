"""Compare exact, recorded model inputs with reconstructed features without board access."""
from pathlib import Path
import hashlib,json,csv
import numpy as np
import onnxruntime as ort
ROOT=Path(__file__).resolve().parents[2]
p=ROOT/'records/reports/offline-slot-rehearsal'
def read(q):return json.loads(q.read_bytes())
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
def main():
    plan=read(ROOT/'configs/experiments/walk_speed_route.json')
    d=read(ROOT/'artifacts/delivery/low-friction-simulation.json')
    assert plan['cross_comparison']['roll_by_role']['selected-first']==d["roll_slot"]
    key=d['slot_sha256'][d["roll_slot"]]
    model=ROOT/read(ROOT/d["model_paths_and_checkpoint_hashes"])["models"][key]["onnx"]
    assert sha(model)==key
    sess=ort.InferenceSession(str(model),providers=["CPUExecutionProvider"])
    home=np.array(plan['policy_home']['official-forward-roll'],np.float32)
    np.testing.assert_array_equal(home,np.array(plan['policy_home'][d["roll_slot"]],np.float32))
    meta=np.fromstring(sess.get_modelmeta().custom_metadata_map["default_joint_pos"],sep=',').astype(np.float32)
    data=dict(np.load(p/"actor.npz"))
    x=data["x"];y=data["y"];applied=data["applied"]
    def predict(u):
        return np.stack([sess.run(None,{sess.get_inputs()[0].name:row[None]})[0].reshape(-1) for row in u.reshape(-1,61)]).reshape(u.shape[:-1]+(14,))
    def targets(a):
        bounds=np.array(plan['environment']['joint_limits'])
        out=np.clip(a+home,bounds[:,0],bounds[:,1])
        neck=plan["neck_test"]
        out[neck["first"]-600:neck["stop"]-600,:,5]+=neck["offset_rad"]
        return out
    exact=predict(x)
    approx=x.copy()
    W,X,Y,Z=data['qpos'][:-1,:,3:7].transpose(2,0,1)
    approx[1:,:,:3]=data['angular_velocity'][:-1]
    approx[1:,:,3:6]=np.stack([2*(W*Y-X*Z),-2*(W*X+Y*Z),2*(X*X+Y*Y)-1],-1)
    approx[1:,:,6:20]=data['qpos'][:-1,:,7:]-home
    approx[1:,:,20:34]=data['qvel'][:-1,:,6:]
    keynames={"gyro":[0,3],"gravity":[3,6],"positions":[6,20],"velocity":[20,34],"physical":[0,34]}
    deltas={}
    for label,(a,b) in keynames.items():
        u=x.copy();u[:,:,a:b]=approx[:,:,a:b]
        diff=abs(u[1:]-x[1:])[:,:,a:b]
        y1=predict(u)
        deltas[label]=dict(feature_max=float(diff.max()),feature_mae=float(diff.mean()),target_mae_deg=float(abs(np.rad2deg(targets(y1)[1:]-targets(exact)[1:])).mean()))
    # Keep exact previous actions, compare k-1 and k on the same 68 input times.
    lags={}
    for label,(a,b) in keynames.items():
        if label=="physical":continue
        for lag in [0,1]:
            u=x.copy()
            u[2:,:,a:b]=approx[2-lag:70-lag,:,a:b]
            error=abs(u[2:,:,a:b]-x[2:,:,a:b])
            diff=abs(np.rad2deg(targets(predict(u))[2:]-targets(exact)[2:]))
            lags[label+"_"+str(lag)]=dict(max=float(error.max()),mean=float(error.mean()),target_mae_deg=float(diff.mean()))
    assert np.max(abs(exact-y))<1e-5 and np.max(abs(targets(exact)[:-1]-applied))<1e-5
    info=dict(lags=lags,input_sha256=sha(p/"actor.npz"),onnx=key,shape=list(x.shape),home_max_rad=float(np.max(abs(meta-home))),output_max_rad=float(np.max(abs(exact-y))),target_max_rad=float(np.max(abs(targets(exact)[:-1]-applied))),recorded_action_target_max_rad=float(np.max(abs(targets(y)[:-1]-applied))),features=deltas)
    print(info)
    (p/'actor.json').write_bytes((json.dumps(info,indent=2)+'\n').encode())
if __name__=="__main__":main()
