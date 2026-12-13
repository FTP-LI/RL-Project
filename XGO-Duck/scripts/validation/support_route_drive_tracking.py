"""Verify fresh foot contacts and prepare fixed-rate posture sequences for case 325."""
from pathlib import Path
import numpy as np,csv,json,hashlib
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/route-drive-tracking'
def check(f,h):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h
    return f
proj=json.loads((root/'project.json').read_bytes())['goal_execution']
poses=[];feet=[];rates=[];rows=[]
for key,group in [('online_standing_transfer','reference'),('route_supply_full','supply')]:
    node=proj[key]
    f=check(root/node['collection'],node['collection_sha256'])
    report=json.loads(check(root/node['result'],node['result_sha256']).read_bytes())
    meta=json.loads(f.read_bytes())
    for role in ('selected-first','selected-repeat'):
        folder=f.parent/role
        b=meta['branches'][role]
        episode=next(z for z in report['results'][role]['commands']['turn-left']['original_command_score']['episode_scores'] if z['world']==325)
        assert episode['valid_controls']==1000
        with np.load(check(folder/'endpoint-contact.npz',b['contact_sha256'])) as z:
            k=z['control']
            np.testing.assert_array_equal(k[1126:],np.arange(1126,2126))
            fresh=z['fresh'][1126:,325,2:4].astype(bool)
            cached=z['cached'][1126:,325,2:4].astype(bool)
        seq=[];v=[];indices=[]
        for chunk in b['chunks']:
            if chunk['last']<1126:continue
            with np.load(check(folder/chunk['file'],chunk['sha256'])) as z:
                include=z['control']>=1126
                indices.extend(z['control'][include])
                seq.extend(z['qpos'][include,325])
                v.extend(z['angular_velocity'][include,325,2])
        np.testing.assert_array_equal(indices,np.arange(1126,2126))
        yaw=np.array(v,float)
        assert abs(yaw.mean()-episode['signed_speed'])<2e-6
        poses.append(seq);feet.append(fresh);rates.append(yaw)
        for sec in range(20):
            take=slice(sec*50,(sec+1)*50)
            contact=fresh[take]
            rows.append(dict(group=group,role=role,second=sec+1,yaw=yaw[take].mean(),both=int(contact.all(1).sum()),
                left_free=int((~contact[:,0]).sum()),right_free=int((~contact[:,1]).sum()),neither=int((~contact.any(1)).sum()),
                mismatches=int((contact!=cached[take]).sum())))
        print(group,role,[(r['second'],round(r['yaw'],2),r['both']) for r in rows[-20:] if r['second'] in (1,2,3,12,13,19,20)])
with (out/'contact325.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
np.savez_compressed(out/'poses325.npz',qpos=poses,feet=feet,rates=rates,k=indices)
