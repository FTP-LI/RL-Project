"""Rebuild causal alert times and compare simultaneous joint, load and motion traces."""
from core_rise_first_hundred import root,checked,arrays,sha,sys,np,json,csv,io
import core_rise_first_hundred as common
out=root/'records/reports/rise-early-spin'
common.out=out
batch=out.parent/'rise-knee-batch'
def read(f):return json.loads(f.read_bytes())
def rows(f):
    with f.open(encoding='utf8') as stream:return list(csv.DictReader(stream))
cfg=read(root/'configs/experiments/rise_early_spin.json')
import hashlib
def check_input(f,h):
    if f.suffix in ('.csv','.md','.json'):
        assert hashlib.sha256(f.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h,f
        return f
    return checked(f,h)
for path,h in cfg['sources'].items():check_input(root/path,h)
gate=cfg['gate']
assert (gate['min_age'],gate['confirm'],gate['rate'],gate['limit'],cfg['thresh'])==(40,2,2.,400,1.)
def norm(x):return np.linalg.norm(x,axis=-1)
def alarms(obs,start,entry):
    consecutive=0;events=[];hit='';both=''
    if entry is None:return events,hit,both
    assert start<=entry+1
    for k in range(max(entry,start),401):
        speed=norm(obs[k-start,:3].astype(float))
        consecutive=consecutive+1 if speed>1. else 0
        if consecutive==2:events.append(k)
        if k-entry>=40 and consecutive>=2 and speed>2.:
            if not hit:hit=k
            if len(events)==2 and not both:both=k
    return events,hit,both
def main():
    ref=read(out/'sources.json');z=arrays(out/'batch.npz',ref['hash'])
    np.testing.assert_array_equal(z['prev'][:,1:],z['target'][:,:-1])
    loads={(t['role'],int(t['world']),int(t['k'])):t for t in rows(batch/'loads.csv')}
    source=rows(out.parent/'rise-second-spin/early.csv')
    tests=[];aligned=[];detail=[]
    for r in source:
        role=r['role'];w=int(r['world']);i=ref['order'].index(role);j=z['worlds'][i].tolist().index(w)
        y={key:val[i,:,j].astype(float) for key,val in z.items() if key!='worlds'}
        o=y['obs'];q=y['qpos'];v=y['qvel'];a=y['target'];u=y['prev'];g=-o[:,3:6]
        entry=int(r['entry']) if r['entry'] else None
        events,hit,both=alarms(o,330,entry)
        second=events[1] if len(events)>1 else ''
        assert str(second)==r['second'] and str(events[0] if events else '')==r['first']
        meta=dict(role=role,world=w)
        tests.append(dict(**meta,entry=entry or '',second=second,hit=hit,in_second=both,
                      lead_ms=(401-hit)*20 if hit else '',stable=int(r['stable']),complete=int(r['complete'])))
        for n in range(81):
            k=n+330;t=loads[role,w,k];rate=norm(o[n,:3]);speed=norm(v[n,3:6])
            assert abs(float(t['observed_speed'])-rate)<2e-5 and abs(float(t['body_speed'])-speed)<2e-5
            if not entry or k<entry:continue
            step=dict(**meta,k=k,age=k-entry,relative_ms=(k-second)*20 if second else '')
            aligned.append(dict(**step,observed=rate,actual=speed,lag=t['gyro_lag'],
               projected=g[n].dot(o[n,:3])/norm(g[n]),tilt=t['observed_tilt'],height=q[n,2],
               left=t['left_bw'],right=t['right_bw'],head=t['head_bw'],trigger=int(k==hit)))
            if not second or abs(k-second)>5:continue
            for l,name in enumerate(common.cfg['names']):
                detail.append(dict(**step,joint=name,previous=u[n,l],target=a[n,l],measured=o[n,6+l]+float(common.cfg['home'][l]),
                      position=q[n,7+l],angular_speed=v[n,6+l],sensed_speed=o[n,20+l]))
    common.emit('alerts',tests);common.emit('alignment',aligned);common.emit('joints',detail)
    for role in ref['order']:
        a=[t for t in tests if t['role']==role]
        print(role,[(t['world'],t['hit'],t['stable'],t['in_second']) for t in a if t['hit']])
if __name__=='__main__':main()
