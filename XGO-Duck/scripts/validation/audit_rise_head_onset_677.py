"""Check every 4ms solve separately from the refreshed control observation."""
from pathlib import Path
from force_rise_turn_wrench import solve,read,sha,check
from response_rise_knee_brake_probe import load as history
import sys,shutil
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-head-onset-677'
folder=root/'records/evaluations'/out.name
cfg=read(root/'configs/experiments/rise_head_onset_677.json')
if '--export' in sys.argv:
    for name in ['results.json',*(r+'.npz' for r in cfg['order'])]:shutil.copyfile(folder/name,out/name)
meta=read(out/'results.json')
parent=read(out.parent/'rise-load-timing/receipt.json')
assert meta['seed']==1257 and meta['physics_steps']==680 and meta['elapsed_controls']==136
assert not meta['hardware_io'] and not meta['learning_updates']
assert meta['worlds']==parent['worlds'] and meta['simulated']==896 and meta['other_playback']==886
idx=meta['worlds'].index(677)
snap=parent['snapshots']['677']
assert meta['snapshots']['677']==dict(snap,order=cfg['order'],wait=0)
assert sha(root/cfg['reference'])==cfg['sources'][cfg['reference']]
with np.load(root/cfg['reference']) as fh:reference=dict(fh)
for mode,old,role in [('ankle','rise-ankle-ninth',1),('knee','rise-knee-brake-probe',0)]:
    archive=out.parent/old
    file=archive/'677.npz'
    assert sha(file)==read(archive/'receipt.json')['traces']['677']
    with np.load(file) as data:np.testing.assert_array_equal(reference[mode][:,idx],data['target'][role,:17])
control=[];solves=[];first=[];series={}
order=cfg['order']
for role in order:
    rec=meta['arms'][role]
    assert rec['restore']['physical']==snap['proof']['physical'] and rec['restore']['motion']==snap['motion']
    f=out/(role+'.npz')
    assert sha(f)==rec['sha256']
    with np.load(f) as fh:z=dict(fh)
    series[role]=z
    assert all(np.isfinite(x).all() for x in z.values())
    np.testing.assert_array_equal(z['k'],np.arange(347,364))
    np.testing.assert_array_equal(z['ticks'],np.repeat(z['k'],5))
    x=z['trace']
    assert x.shape==(85,91)
    np.testing.assert_array_equal(x[::5,:21],z['q'])
    np.testing.assert_array_equal(x[::5,21:41],z['v'])
    np.testing.assert_array_equal(x[:-1,47:88],x[1:,:41])
    np.testing.assert_allclose(z['target'],z['received'],atol=2e-5,rtol=0)
    np.testing.assert_allclose(z['prev'][1:],z['received'][:-1,idx],atol=2e-5,rtol=0)
    assert abs(np.diff(z['received'],axis=0)).max()<.040002
    mode=rec['mode']
    np.testing.assert_array_equal(z['target'],z['proposal'] if mode=='live' else reference[mode])
    for n in ('q','v','prev','obs','lags','head','feet','loads','target'):
        np.testing.assert_array_equal(z[n][0],series[order[0]][n][0])
    assert rec['entry']==354 and np.all(z['lags']==1)
    per=solve(dict(q=x[:,:21],contacts=z['contacts'],count=z['count'],com=z['com'],constraint=x[:,41:47],normal=z['normal']))
    for j,k in enumerate(z['ticks']):
        c=z['contacts'][j,:z['count'][j]].astype(float)
        def group(n):return c[c[:,0]==n]
        head=group(1);left=group(2)
        p=(head[:,1:4]-z['com'][j])*1000
        center=np.average(p,axis=0,weights=head[:,6]) if len(head) else ['']*3
        soles=(left[:,1:3]-x[j,:2])*1000
        solves.append(dict(role=role,step=k,sub=j%5+1,ms=4*(j+1),head_points=len(head),head_N=per['head_N'][j],
            head_bw=per['head_N'][j]/z['weight'],head_x_mm=center[0],head_y_mm=center[1],
            left_N=per['left_N'][j],right_N=per['right_N'][j],left_points=len(left),
            left_min_x_mm=soles[:,0].min() if len(left) else '',left_max_x_mm=soles[:,0].max() if len(left) else '',
            rate_before=x[j,40],actuator=x[j,88],constraint=x[j,89],accel=x[j,90],rate_after=x[j,87]))
    for i,k in enumerate(z['k']):
        control.append(dict(role=role,k=k,ms=20*i,prior_exit_bw=z['normal'][i*5-1,1]/z['weight'] if i else '',
            head_bw=z['loads'][i,0],left_bw=z['loads'][i,1],right_bw=z['loads'][i,2],head_flag=int(z['head'][i]),
            gyro_lag=z['lags'][i,0],gravity_lag=z['lags'][i,1],ankle_measured=z['v'][i,19],ankle_observed=z['obs'][i,33],
            ankle_proposed=z['proposal'][i,idx,13],ankle_sent=z['received'][i,idx,13],age=z['offset'][i]))
for m in ('ankle','knee'):
    a,b=[series[m+'-'+h] for h in 'ab']
    np.testing.assert_array_equal(a['received'],b['received'])
    for i in range(85):
        x,y=[v['trace'][i] for v in (a,b)]
        row=dict(mode=m,k=347+i//5,sub=i%5+1,ms=(i+1)*4)
        for j,n in enumerate(['head','left','right'],1):
            row[n+'_N']=float(a['normal'][i,j])-float(b['normal'][i,j])
            row[n+'_presence_changed']=int((a['normal'][i,j]>0)!=(b['normal'][i,j]>0))
        row.update(rate_before=x[40]-y[40],rate_after=x[87]-y[87],drive=x[88]-y[88],constraint=x[89]-y[89])
        first.append(row)
for name,rows in [('solves677',solves),('controls677',control),('fixed677',first)]:check(out/(name+'.csv'),rows)
print('Verified 8 restores, 680 solved contact records, 136 observations and two identical-command pairs')
