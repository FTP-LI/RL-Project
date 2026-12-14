"""Extract same-world, same-handoff traces without changing any recorded control."""
from review_standing_transfer_repeatability import verified,read,motor,ROOT,window
import numpy as np
out=ROOT/'records/reports/rise-late-rebound'
spec=read(ROOT/'configs/experiments/rise_late_rebound.json')
samples=[];first=None
for name,digest in spec['source'].items():verified(ROOT/name,digest)
for group,role,world,entry in spec['cases']:
    f=ROOT/'records/evaluations'/group
    cfg=read(ROOT/'configs/experiments'/(group.replace('-','_')+'.json'))
    m=read(f/'collection.json');b=m['branches'][role]
    proof=read(verified(f/'handoff.json',m['handoff_sha256']))
    keys=(proof,cfg['composition']['foot_friction'],cfg['environment']['seed'],cfg['models']['stand-and-base']['model_sha256'])
    if first is None:first=keys
    assert keys==first and keys[1:3]==(1.,1257)
    assert m['qpos_joint_addresses']==list(range(7,21))
    loc=f/role
    logs=read(verified(loc/'pivot-journal/dwell-events.json',b['dwell-events.json']))
    assert next(e['control'] for e in logs[str(world)] if e['entry'])==entry
    lo,hi=entry-10,entry+65
    a=window(loc,b,lo,hi)
    cmd,obs=motor(loc,b)
    with np.load(verified(loc/'endpoint-contact.npz',b['contact_sha256'])) as z:
        fresh=z['fresh'][lo:hi+1,world,1:4]
    samples.append(dict(k=a['control'],rate=a['angular_velocity'][:,world],q=a['qpos'][:,world,7:],
                        v=a['qvel'][:,world,6:],contact=fresh,scored_feet=a['original_feet'][:,world],
                        target=cmd[lo-100:hi-99,world],before=cmd[lo-101:hi-100,world],obs=obs[lo-100:hi-99,world,:6]))
np.savez_compressed(out/'aligned.npz',**{k:np.stack([s[k] for s in samples]) for k in samples[0]})
print('verified',len(samples),'traces')
