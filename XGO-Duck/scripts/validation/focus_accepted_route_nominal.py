"""Save only frames used in the three-case comparison; confirm the original chunks at final scoring."""
from pathlib import Path
import hashlib,json,csv,sys
import numpy as np
from review_standing_transfer_repeatability import read,verified,ROOT,table
OUT=ROOT/'records/reports/accepted-route-nominal'
STAGE=OUT.name
IDS=[316,297,439]
def main():
    src=ROOT/'records/evaluations'/STAGE
    f=src/'selected-first'
    paths=[];stats=[];parts=[];digests={}
    fields=['qpos','head_contact','original_feet','angular_velocity','active','height','joint_envelope_ok']
    for a in range(100,600,100):
        path=f/f'trace-{a+1:04d}-{a+100:04d}.npz'
        digests[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as z:
            np.testing.assert_array_equal(z['control'],np.arange(a+1,a+101))
            parts.append({k:z[k][:,IDS] for k in fields})
    old=OUT/'focus-sources.json'
    if old.exists():assert read(old)==digests
    if (src/'collection.json').exists():
        c=read(src/'collection.json')
        blobs={j['file']:j['sha256'] for j in c['branches']['selected-first']['chunks']}
        assert all(blobs[fn]==digest for fn,digest in digests.items())
        print('verified against final collection')
    old.write_text(json.dumps(digests,indent=2)+'\n')
    z={k:np.concatenate([v[k] for v in parts]) for k in fields}
    q=z['qpos']
    tilt=np.degrees(np.arccos((1-2*(q[:,:,4:6].astype(float)**2).sum(2)).clip(-1,1)))
    rate=np.linalg.norm(z['angular_velocity'],axis=2)
    ok=(tilt<=15)&(rate<=1)&(abs(z['height']-.139158)<=.02)&z['original_feet'].all(-1)&z['active']&z['joint_envelope_ok']
    for i,w in enumerate(IDS):
        for k in range(175,551):
            t=k-101
            stats.append(dict(world=w,k=k,tilt=round(float(tilt[t,i]),5),speed=round(float(rate[t,i]),5),
                height=z['height'][t,i],head=int(z['head_contact'][t,i]),left=int(z['original_feet'][t,i,0]),
                right=int(z['original_feet'][t,i,1]),stable=int(ok[t,i])))
        print(w,int(ok[300:450,i].sum()),[t+401 for t,x in enumerate(ok[300:450,i]) if not x][:4])
    table(OUT/'focus.csv',stats)
    np.savez_compressed(OUT/'focus.npz',worlds=IDS,q=q[74:450])
if __name__=='__main__':main()
