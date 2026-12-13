"""Offline 68-frame comparison using the recorded previous action for every row."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import onnxruntime as ort
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/offline-slot-rehearsal'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    timing=read(OUT/"timing.json")
    assert [(timing[k]['delay_min'],timing[k]['delay_max']) for k in ['base_ang_vel','projected_gravity','joint_pos','joint_vel']]==[(0,1),(0,1),(0,0),(1,1)]
    spec=read(OUT/'actor.json')
    assert sha(OUT/"actor.npz")==spec['input_sha256']
    z=dict(np.load(OUT/"actor.npz"))
    listing=read(ROOT/'artifacts/delivery/low-friction-simulation.json')
    model=ROOT/read(ROOT/listing['model_paths_and_checkpoint_hashes'])['models'][spec['onnx']]['onnx']
    assert sha(model)==spec["onnx"]
    ort_session=ort.InferenceSession(str(model),providers=['CPUExecutionProvider'])
    x=z["x"][2:]
    home=np.fromstring(ort_session.get_modelmeta().custom_metadata_map["default_joint_pos"],sep=",").astype(np.float32)
    limit=np.array(read(ROOT/'configs/experiments/walk_speed_route.json')['environment']['joint_limits'])
    def targets(obs):
        flat=obs.reshape(-1,61)
        raw=np.stack([ort_session.run(None,{ort_session.get_inputs()[0].name:r[None]})[0].reshape(-1) for r in flat])
        # An equal additive neck term cancels from target differences after clipping.
        return np.clip(raw+home,limit[:,0],limit[:,1]).reshape(68,3,14)
    y=targets(x)
    w,i,j,k=z['qpos'][:,:,3:7].transpose(2,0,1)
    grav=np.stack([2*(w*j-i*k),-2*(w*i+j*k),2*(i*i+j*j)-1],-1)
    rows=[]
    for label,gv,gg,lag in [('simultaneous',0,0,0),('velocity',0,0,1),('gyro',1,0,1),('gravity',0,1,1),('both',1,1,1)]:
        sample=x.copy()
        sample[:,:,:3]=z['angular_velocity'][1-gv:69-gv]
        sample[:,:,3:6]=grav[1-gg:69-gg]
        sample[:,:,6:20]=z['qpos'][1:69,:,7:]-home
        sample[:,:,20:34]=z['qvel'][1-lag:69-lag,:,6:]
        assert np.array_equal(sample[:,:,34:],x[:,:,34:])
        pos_error=abs(sample[:,:,6:20]-x[:,:,6:20])
        vel_error=abs(sample[:,:,20:34]-x[:,:,20:34])
        assert pos_error.max()<=.01001
        if lag:assert vel_error.max()<=.25001
        delta=np.rad2deg(abs(targets(sample)-y))
        for n,world in enumerate(z['world']):
            rows.append(dict(setup=label,world=world,frames=68,gyro_lag=gv,gravity_lag=gg,position_lag=0,velocity_lag=lag,
                max_pos_rad=float(pos_error[:,n].max()),max_velocity_rad_s=float(vel_error[:,n].max()),
                mae_deg=float(delta[:,n].mean()),p95_deg=float(np.percentile(delta[:,n],95)),max_deg=float(delta[:,n].max())))
        print(label,round(float(delta.mean()),5),np.round(delta.mean((0,2)),4),flush=True)
    with (OUT/'timing-errors.csv').open('w',encoding='utf8',newline="") as f:
        t=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");t.writeheader();t.writerows(rows)
if __name__=='__main__':main()
