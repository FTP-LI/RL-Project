"""Test every observed actuator channel and voltage sample around release."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
root=Path(__file__).resolve().parents[2]
stage='route-drive-release'
out=root/'records/reports'/stage
raw=root/'records/evaluations'/stage
pre=out.with_name('route-drive-preflight')
cfg=json.loads((root/'configs/experiments/route_drive_preflight.json').read_bytes())
sources=json.loads((pre/'sources.json').read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(file,rows):
    with (out/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
profiles=[];scores=[];detail=[];proof={}
for arm,(volts,ticks) in cfg['arms'].items():
    folder=raw/arm
    if not (folder/'release.json').is_file():continue
    msg=json.loads((folder/'release.json').read_bytes())
    assert sha(folder/'motor.npz')==msg['motor_sha256']
    assert (msg['controls'],msg['solves'],msg['motor_ticks'])==(104,540,520)
    assert not msg['learning_updates'] and not msg['hardware_io']
    drive=raw.with_name('route-drive-preflight')/('matched-'+arm)/'drive.npz'
    assert sha(drive)==sources['evidence'][arm]['fields']
    with np.load(drive) as z:vin,gain=z['supply'],z['drop_gain']
    with np.load(folder/'motor.npz') as z:data=dict(z)
    np.testing.assert_array_equal(data['control'],np.repeat(np.arange(99,104),5))
    np.testing.assert_array_equal(data['motor_interval'],np.arange(496,521))
    q,act=data['requested'],data['delayed']
    assert q.shape==act.shape==(25,896,14)
    np.testing.assert_array_equal(q[:-ticks],act[ticks:])
    switches=np.flatnonzero((q[1:]!=q[:-1]).any(axis=(1,2)))+1
    assert 5 in switches
    assert np.count_nonzero(q[5]!=q[4])>0
    expected=np.maximum(vin-gain*abs(data['previous_motor']).sum(-1,keepdims=True),msg['supply_floor'])
    true=data['effective_supply_v']
    np.testing.assert_allclose(expected,true,atol=1e-6,rtol=0)
    error=abs(expected-true)
    vals=abs(q[5]-q[4]);w,j=np.unravel_index(vals.argmax(),vals.shape)
    for i in range(25):
        profiles.append(dict(arm=arm,interval=i+496,control=int(data['control'][i]),offset_ms=4*(i-5),
            voltage_median=np.median(true[i]),voltage_min=true[i].min(),voltage_max=true[i].max(),max_residual=error[i].max(),
            changed_requests=int(np.count_nonzero(q[i]!=q[i-1])) if i else '',changed_outputs=int(np.count_nonzero(act[i]!=act[i-1])) if i else '',
            world=w,joint=sources['channels']['joint_names'][j],command=q[i,w,j],received=act[i,w,j]))
    for world in range(896):
        detail.append(dict(arm=arm,world=world,pose=data['poses'][world],min_supply=true[:,world].min(),
            median_supply=np.median(true[:,world]),min_drop=(vin[world]-true[:,world]).min(),peak_abs_torque=abs(data['motor_torque_request_nm'][:,world]).max()))
    counts=msg['pose_counts']
    scores.append(dict(arm=arm,supply=volts,delay_ms=4*ticks,samples=(25-ticks)*896*14,
        changes_at_release=np.count_nonzero(q[5]!=q[4]),observed_first_interval=501+ticks,
        voltage_median=np.median(true),voltage_min=true.min(),voltage_max=true.max(),max_residual=error.max(),
        **counts))
    proof[arm]=dict(motor=msg['motor_sha256'],release=sha(folder/'release.json'),drive=sha(drive))
    print(scores[-1])
if len(scores)==3:
    for path,rows in [('summary.csv',scores),('trace.csv',profiles),('releases.csv',detail)]:save(path,rows)
    (out/'evidence.json').write_text(json.dumps(proof,indent=2)+'\n')
