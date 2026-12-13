"""Pair only complete command traces and verify recorded speed against episode results."""
from pathlib import Path
import numpy as np,csv,json,hashlib,sys
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/route-drive-tracking'
def read(f,h=None):
    raw=f.read_bytes()
    if h:assert hashlib.sha256(raw).hexdigest()==h
    return json.loads(raw)
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
spec=read(root/'configs/experiments/route_drive_tracking.json')
nodes=read(root/'project.json')['goal_execution']
catalog=[];all_data={};turn=[];sources={}
for key,h in spec['source_protocol_sha256'].items():
    if '--preview' in sys.argv and key=='route_lag_full':continue
    node=nodes[key]
    assert node['protocol_sha256']==h
    cfg=read(root/node['protocol'],h)
    folder=(root/node['collection']).parent
    meta=read(folder/'collection.json',node['collection_sha256'])
    score=read(root/node['result'],node['result_sha256'])
    sources[key]={x:node[x] for x in ['protocol_sha256','collection_sha256','result_sha256']}
    assert score['protocol_sha256']==h and score['collection_sha256']==node['collection_sha256']
    assert cfg['environment']['seed']==1257 and cfg['composition']['foot_friction']==.8
    assert score['learning_updates']==0 and not score['hardware_io']
    group={'online_standing_transfer':'reference','route_supply_full':'supply','route_lag_full':'lag'}[key]
    for role,b in meta['branches'].items():
        row=score['results'][role]
        assert row['controls']==b['controls']
        catalog.append(dict(group=group,role=role,controls=b['controls']))
        if b['controls']!=2125:continue
        raw={k:[] for k in ('control','angular_velocity','velocity')}
        for chunk in b['chunks']:
            if chunk['last']<spec['first']:continue
            f=folder/role/chunk['file']
            assert hashlib.sha256(f.read_bytes()).hexdigest()==chunk['sha256']
            with np.load(f) as z:
                ok=z['control']>=spec['first']
                for name in raw:raw[name].append(z[name][ok])
        a={name:np.concatenate(x) for name,x in raw.items()}
        np.testing.assert_array_equal(a['control'],np.arange(1126,2126))
        for name in spec['commands']:
            goal=cfg['seven_command']['commands'][name]
            axis=int(np.argmax(np.abs(goal)))
            target=abs(goal[axis])
            val=a['angular_velocity'][:,:,2] if axis==2 else a['velocity'][:,:,axis]
            val=val.astype(float)*np.sign(goal[axis])
            commands=row['commands'][name]['original_command_score']['episode_scores']
            assert len(commands)==len({z['world'] for z in commands})
            valid={z['world']:z for z in commands if z['valid_controls']==1000}
            for w,z in valid.items():
                assert w in cfg['seven_command']['groups'][name]
                assert abs(val[:,w].mean()-z['signed_speed'])<2e-6
                if axis==2:
                    assert abs(abs(val[:,w]-target).mean()-z['yaw_error'])<2e-6
            all_data[name,group,role]=target,valid,val
            if name=='turn-left':
                z=next((v for v in commands if v['world']==325),None)
                print(group,role,'325:',(z['valid_controls'],z['signed_speed'],z['yaw_error'],z['failed_checks']) if z else 'not entered')
                if 325 in valid:
                    for k,speed in enumerate(val[:,325]):
                        turn.append(dict(group=group,role=role,k=k+1126,rate=speed,goal=target,success=int(z['success']),reported_speed=z['signed_speed'],reported_yaw_error=z['yaw_error'],failed=' '.join(z['failed_checks'])))
series=[];summary=[]
for name in spec['commands']:
    blocks={key:val for key,val in all_data.items() if key[0]==name}
    common=sorted(set.intersection(*(set(value[1]) for value in blocks.values())))
    assert common and len(set(v[0] for v in blocks.values()))==1
    for (_,group,role),(target,valid,val) in blocks.items():
        speed=val[:,common].reshape(20,50,-1).mean(1)
        error=abs(speed-target)
        print(name,group,role,len(common),round(speed.mean(),4),round(error[:5].mean(),4),round(error[5:].mean(),4))
        summary.append(dict(group=group,role=role,command=name,target=target,full=len(valid),common=len(common),
            speed=speed.mean(),first5=error[:5].mean(),last15=error[5:].mean(),all20=error.mean()))
        for j,w in enumerate(common):
            series.append(dict(group=group,role=role,command=name,target=target,world=w,reported=valid[w]['signed_speed'],
                **{'s'+str(t+1):round(speed[t,j],8) for t in range(20)}))
if '--preview' not in sys.argv:
    assert len(catalog)==6
    save('runs.csv',catalog);save('seconds.csv',series);save('summary.csv',summary);save('turn325.csv',turn)
    (out/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
