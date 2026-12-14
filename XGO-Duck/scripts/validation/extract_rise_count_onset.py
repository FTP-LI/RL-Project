"""Extract only the overlap needed to verify gate decisions and substep responses."""
from pathlib import Path
import json,hashlib,numpy as np
base=Path(__file__).resolve().parents[2]
parent='stand-velocity-counts'
out=base/'records/reports/rise-count-onset'
raw=base/'records/evaluations'/parent
def load(f,sha):
    b=f.read_bytes()
    assert hashlib.sha256(b).hexdigest()==sha
    return json.loads(b)
if __name__=='__main__':
    import torch,io
    node=json.loads((base/'project.json').read_bytes())['goal_execution']['stand_velocity_counts']
    log=load(raw/'collection.json',node['collection_sha256'])
    snap=load(raw/'decision.json',log['decision_sha256'])
    payload=(Path.home()/'XGO-Duck'/parent/'paths.pt').read_bytes()
    assert hashlib.sha256(payload).hexdigest()==snap['paths_sha256']
    memory=torch.load(io.BytesIO(payload),weights_only=False,map_location='cpu')
    src=out.parent/parent
    with np.load(src/'handoff-traces.npz') as a:d=dict(a)
    ids=d['worlds'];roles=d['roles']
    offsets=[memory['rises'][int(w)]['advance'] for w in ids]
    assert all(memory['rises'][int(w)]['entry'] is None for w in ids)
    print('Clock offsets',list(zip(ids.tolist(),offsets)))
    packs=[];heads=[]
    for i,r in enumerate(roles):
        b=log['branches'][r];folder=raw/r
        records=load(folder/'pivot-journal/confirmation.json',b['confirmation.json'])
        events=load(folder/'pivot-journal/dwell-events.json',b['dwell-events.json'])
        assert not any(e['skip'] for t in events.values() for e in t if e['control']>=341)
        assert all([a['k'] for a in records[str(w)]]==list(range(341,431)) for w in ids)
        heads.append(np.array([[e['head'] for e in records[str(w)]] for w in ids],bool).T)
        f=folder/'substeps.npz'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==b['substeps']
        with np.load(f) as z:
            np.testing.assert_array_equal(ids,z['ids'])
            np.testing.assert_array_equal(d['q'][i],z['begin_qpos'])
            np.testing.assert_array_equal(d['v'][i],z['begin_qvel'])
            np.testing.assert_array_equal(d['u'][i,:-1].repeat(5,axis=0),z['target'])
            sel=[ids.tolist().index(w) for w in [297,439,677]]
            packs.append({k:z[k][:125,sel] for k in ('post_qpos','post_qvel','qfrc_actuator','qfrc_constraint','post_bw','target')})
    cfg=json.loads((base/node['protocol']).read_bytes())
    gate=cfg['upright_transfer']
    print(gate)
    np.savez_compressed(out/'onset.npz',worlds=ids,roles=roles,heads=heads,offsets=offsets,names=cfg['walking']['joint_names'],
                       **{key:np.stack([p[key] for p in packs]) for key in packs[0]})
