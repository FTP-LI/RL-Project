"""Check signed speeds only for trajectories that actually reached the 20-second command."""
import numpy as np, csv, json, hashlib,sys
from pathlib import Path
from review_online_second_dwell import ROOT,read,verified,table
OUT=ROOT/'records/reports/support-delay-route'
log=read(ROOT/'project.json')['goal_execution']
def source(key):
    stage=log[key]
    cfg=read(verified(ROOT/stage['protocol'],stage['protocol_sha256']))
    assert cfg['composition']['foot_friction']==1. and cfg['environment']['seed']==1257
    ledger=read(verified(ROOT/stage['collection'],stage['collection_sha256']))
    results=read(verified(ROOT/stage['result'],stage['result_sha256']))['results']
    records=[]
    for role,branch in ledger['branches'].items():
        if branch['controls']!=2125:
            print(key,role,'no speed observations, ended at',branch['controls'])
            continue
        folder=ROOT/cfg['record']/role
        parts=[]
        for c in branch['chunks']:
            if c['last']<=1125:continue
            with np.load(verified(folder/c['file'],c['sha256'])) as z:
                mask=z['control']>1125
                parts.append({k:z[k][mask] for k in ('control','velocity','mode')})
        tr={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        np.testing.assert_array_equal(tr['control'],np.arange(1126,2126))
        for name in ('forward','strafe-left','strafe-right'):
            axis=0 if name=='forward' else 1
            command=cfg['seven_command']['commands'][name][axis]
            score=results[role]['commands'][name]['original_command_score']
            ids=sorted(set(cfg['seven_command']['groups'][name]) & set(branch['command_entry_worlds']))
            episodes={e['world']:e for e in score['episode_scores']}
            assert set(episodes)==set(ids)
            speed=np.sign(command)*tr['velocity'][:,ids,axis].astype(float).T
            for world,series in zip(ids,speed):
                item=episodes[world]
                if item['valid_controls']!=1000 or not (tr['mode'][:,world]==2).all():
                    print('short',role,world,item['valid_controls'])
                    continue
                blocks=series.reshape(20,50).mean(1)
                np.testing.assert_allclose(blocks.mean(),item['signed_speed'],atol=2e-6)
                # The original functional gate drops second 1 and uses both horizontal axes.
                # The separate tracking analysis uses the requested axis for all 20 seconds.
                means=tr['velocity'][50:,world,:2].astype(float).reshape(19,50,2).mean(axis=1)
                planar=np.linalg.norm(means-np.array(cfg['seven_command']['commands'][name][:2]),axis=1).mean()
                np.testing.assert_allclose(planar,item['block_error'],atol=2e-6)
                records.append(dict(arm=key,role=role,command=name,world=world,target=abs(command),planar_2_20=planar,**{f's{s+1:02}':v for s,v in enumerate(blocks)}))
    return records
if __name__=='__main__':
    rows=source('accepted_route_nominal')
    print('nominal',len(rows))
    if '--base' not in sys.argv:
        rows.extend(source('support_delay_route'))
        table(OUT/'speeds.csv',rows)
