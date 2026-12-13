"""Verify three zero-physics GPU resets against the original source, keeping each variable separate."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
root=Path(__file__).resolve().parents[2]
stage='route-drive-preflight'
raw=root/'records/evaluations'/stage
out=root/'records/reports'/stage
spec=root/'configs/experiments/route_drive_preflight.json'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path,h=None):
    if h:assert sha(path)==h
    return json.loads(path.read_bytes())
cfg=read(spec)
prior=read(root/cfg['source'],cfg['sha256'])
old=root/prior['friction_development']['startup_fields']
rows=[];errors=[];sources={}
def arrays(f,h):
    assert sha(f)==h
    with np.load(f) as z:return dict(z)
for arm,(volts,ticks) in cfg['arms'].items():
    folder=raw/('matched-'+arm)
    p=read(folder/'probe.json')
    proof=read(folder/'proof.json',p['actor_sha256'])
    reset=arrays(folder/'reset.npz',proof['reset_sha256'])
    drive=arrays(folder/'drive.npz',p['fields_sha256'])
    assert p['setup_sha256']==proof['protocol_sha256']==sha(spec)
    assert p['physics_steps']==proof['physical_substeps']==0 and not p['hardware_io']
    assert (p['ticks'],p['voltage'])==(ticks,volts) and p['channels']['joint_names']==prior['walking']['joint_names']
    assert p['physics_dt']==.004 and p['step_dt']==.02
    assert reset['actor'].shape==(896,61)
    np.testing.assert_allclose(drive['supply'],volts,atol=5e-7,rtol=0)
    if arm=='reference':
        refreset,refdrive,channels=reset,drive,p['channels']
        with np.load(old) as z:
            assert set(z.files)==set(drive)-{'supply','drop_gain','nominal','prior','ceiling'}
            for k in z.files:np.testing.assert_array_equal(drive[k],z[k],err_msg=k)
    assert refreset.keys()==reset.keys() and refdrive.keys()==drive.keys() and channels==p['channels']
    for k in reset:np.testing.assert_array_equal(reset[k],refreset[k],err_msg=k)
    changed=[]
    for k in drive:
        if not np.array_equal(drive[k],refdrive[k]):changed.append(k)
    assert changed==(['supply'] if arm=='supply' else [])
    assert set(proof['max_abs_model_errors'])==set(prior['models'])
    for role,v in proof['max_abs_model_errors'].items():
        errors.append(dict(arm=arm,role=role,model_sha256=prior['models'][role]['model_sha256'],max_error=v))
    rows.append(dict(arm=arm,worlds=896,control_ms=20,physics_ms=4,configured_voltage=float(drive['supply'].mean(dtype=float)),
        lag_ticks=ticks,lag_ms=ticks*4,models=len(set(x['model_sha256'] for x in errors)),roles=len(prior['models']),
        compared_states=proof['actual_reset_observations'],max_error=max(proof['max_abs_model_errors'].values()),
        same_reset_fields=len(reset),physical_arrays=len(drive)-5,changed_supply_count=int((drive['supply']!=refdrive['supply']).sum()),steps=0))
    sources[arm]=dict(probe=sha(folder/'probe.json'),reset=proof['reset_sha256'],fields=p['fields_sha256'],model_comparison=p['actor_sha256'])
prior=arrays(raw/'isolated-reference/reset.npz',read(raw/'isolated-reference/proof.json')['reset_sha256'])
low=arrays(raw/'isolated-supply/reset.npz',read(raw/'isolated-supply/proof.json')['reset_sha256'])
for key in prior:
    if key!='ctrl':np.testing.assert_array_equal(prior[key],low[key])
    np.testing.assert_array_equal(prior[key],refreset[key])
delta=float(abs(low['ctrl']-prior['ctrl']*7.4/7.7).max())
assert int((low['ctrl']!=prior['ctrl']).sum())==8960 and delta<1e-7
initial=dict(elements=int(prior['ctrl'].size),different=8960,scale_residual=delta,
    control_sha256=sha(raw/'isolated-reference/reset.npz'),supply_sha256=sha(raw/'isolated-supply/reset.npz'))
for file,items in [('summary.csv',rows),('inference.csv',errors)]:
    with (out/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0],lineterminator='\n')
        w.writeheader();w.writerows(items)
(out/'sources.json').write_text(json.dumps(dict(initial=initial,ceiling=refdrive["ceiling"].tolist(),evidence=sources,channels=channels,archived_arrays=sha(old)),indent=2)+'\n')
print(rows)
