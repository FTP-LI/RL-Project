"""Compare solved 2 ms tilt-speed intervals on the common release clock."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'records/reports/getup-release-turn'
def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def analyze():
    node = read(ROOT/'project.json')['goal_execution']['getup_left_share']
    collection = ROOT/node['collection']
    assert sha(collection) == node['collection_sha256']
    raw = read(collection)
    rows = {}
    for role in ('original-first', 'original-repeat'):
        folder = collection.parent/role
        receipt = raw['branches'][role]
        trace = folder/'native-load-torque.npz'
        targets = folder/'pre-roll-standing.npz'
        assert sha(trace)==receipt['native_sha256'] and sha(targets)==receipt['standing_sha256']
        with np.load(trace) as z:
            mask = (z['control']>=100)&(z['control']<120)
            np.testing.assert_array_equal(z['control'][mask], np.repeat(np.arange(100,120),10))
            assert np.allclose(z['dt'][mask],.002)
            q = z['sample_qpos'][mask].astype(float)
            loads = z['load_bw'][mask,: ,1:4]
            ids = list(z['worlds'])
        tilt = np.degrees(np.arccos(np.clip(1-2*(q[...,4]**2+q[...,5]**2),-1,1)))
        speed = -np.diff(tilt,axis=0)/.002
        names=read(collection.parent/'protocol.json')['walking']['joint_names']
        with np.load(targets) as z:
            command=z['actual_target'][99,:,names.index('head_roll')]
        rows[role]={}
        for world,success in ((297,798),(677,344)):
            i,j=ids.index(world),ids.index(success)
            events={}
            for label,length,positive in [('early',2,True),('sustained',10,True),('relative',5,False)]:
                for threshold in (5,10,20):
                    good=(speed[:,j]-speed[:,i])>=threshold
                    if positive:good &= speed[:,j]>0
                    where=np.flatnonzero(np.convolve(good.astype(int),np.ones(length),'valid')==length)
                    if len(where):
                        k=int(where[0])
                        events[f'{label}_{threshold}']=dict(end_ms=(k+2)*2,control=100+(k+1)//10,
                            speed_deg_s=speed[k,[i,j]].tolist(),head_left_right_bw=loads[k+1,[i,j]].tolist())
            rows[role][world]=dict(success=success,events=events,release_head_roll_gap=float(command[success]-command[world]))
    OUT.mkdir(exist_ok=True)
    (OUT/'alignment.json').write_text(json.dumps(dict(source=node['collection'],source_sha256=sha(collection),roles=rows),indent=2)+'\n')
if __name__=='__main__':analyze()

