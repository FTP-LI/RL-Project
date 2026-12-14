"""Paired first-effect replay. Split path displacement from the saturated controller integral."""
from pathlib import Path
import json,sys,numpy as np,csv
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-wait-confirm'
def table(f):
    with (out/f).open() as h:return list(csv.DictReader(h))
events=[x for x in table('handoff.csv') if x['role']=='wait-confirm' and x['first_effect']]
path=out/'effect.npz'
if '--extract' in sys.argv:
    from review_standing_transfer_repeatability import verified,read
    node=read(base/'project.json')['goal_execution']['rise_wait_confirm']
    coll=verified(base/node['collection'],node['collection_sha256'])
    cfg=read(verified(base/node['protocol'],node['protocol_sha256']))
    b=read(coll)['branches']['wait-confirm']
    journal=coll.parent/'wait-confirm/pivot-journal'
    source=read(verified(journal/'confirmation.json',b['confirmation.json']))
    selection=read(verified(journal/'measured-selection.json',b['measured-selection.json']))
    packets=[];paths=[]
    for e in events:
        t=int(e['first_ready']);w=e['world']
        rows=[r for r in source[w] if t<=r['k']<=t+1]
        assert len(rows)==2 and rows[0]['defer'] and rows[1]['reference'] is not None
        packets.append(rows)
        digest=next(x['path_sha256'] for x in selection if x['world']==int(w))
        with np.load(verified(journal/f'measured-path-{w}.npz',digest)) as z:paths.append(z['planned_qpos'][177:202,7:])
    np.savez_compressed(path,limits=cfg['environment']['joint_limits'],names=cfg['walking']['joint_names'],
        plans=np.asarray(paths,np.float32),worlds=[int(x['world']) for x in events],
        **{k:np.array([[r[k] for r in seq] for seq in packets],np.float32) for k in
           ('clock','after','before_integral','prev','integral','sent','reference')})
with np.load(path) as z:d=dict(z)
with np.load(out/'handoff-traces.npz') as z:states=dict(z)
legs=[0,1,2,3,4,9,10,11,12,13]
data=[]
for i,event in enumerate(events):
    w=int(event['world']);start=int(event['first_ready'])
    assert w==d['worlds'][i] and int(event['first_effect'])==start+1
    j=states['worlds'].tolist().index(w)
    assert abs(d['plans'][i,:24]-d['plans'][i,23]).max()<1e-7
    integ=d['before_integral'][i,0]
    for m in range(2):
        k=start+m;t=k-317
        q=states['q'][2,t,j];load=states['bw'][2,t,j,1:]
        row=next(r for r in table('gate.csv') if r['role']=='wait-confirm' and int(r['world'])==w and int(r['k'])==k)
        assert int(row['after'])==d['after'][i,m]
        np.testing.assert_array_equal(integ,d['before_integral'][i,m])
        def evaluate(clock):
            goal=d['plans'][i,clock-352]
            integral=integ.copy()
            active=min(load)>=.01 and q[2]>=.110 and 1-2*(q[4]**2+q[5]**2)>=np.cos(np.deg2rad(25))
            if active:integral[legs]=np.clip(integral[legs]+.1*(goal[legs]-q[7:][legs]),-.12,.12)
            prev=d['prev'][i,m]
            y=prev+np.clip(np.clip(goal+integral,*d['limits'].astype(np.float32).T)-prev,-.04,.04)
            if clock>=375 and prev[5]<=d['limits'][5,0]+1e-5 and y[5]>prev[5]+1e-5:y[5]=prev[5]
            return goal,integral,y
        ref=evaluate(375+m);alt=evaluate(int(d['after'][i,m]))
        np.testing.assert_allclose(ref[2],d['reference'][i,m],atol=2e-6,rtol=0)
        np.testing.assert_allclose(alt[2],d['sent'][i,m],atol=2e-6,rtol=0)
        np.testing.assert_allclose(alt[2],states['u'][2,t,j],atol=2e-5,rtol=0)
        np.testing.assert_array_equal(alt[1],d['integral'][i,m])
        if not m:
            for left,right in zip(ref,alt):np.testing.assert_array_equal(left,right)
        integ=alt[1]
    h=int(abs(alt[2]-ref[2]).argmax())
    data.append(dict(world=w,first_wait=start,first_effect=k,original_clock=376,candidate_clock=int(d['after'][i,1]),
        joint=d['names'][h],path_diff=alt[0][h]-ref[0][h],integral_diff=alt[1][h]-ref[1][h],
        command_diff=alt[2][h]-ref[2][h],actual_diff=states['u'][2,t,j,h]-ref[2][h]))
f=out/'effects.csv'
if '--extract' in sys.argv:
    with f.open('w',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=list(data[0]),lineterminator='\n');writer.writeheader();writer.writerows(data)
assert table(f.name)==[{k:str(v) for k,v in r.items()} for r in data]
print('Reconstructed',len(data),'first-effect pairs, 14 joints each, path and integral separately')
