"""Extract the full development handoff population. Local full traces are needed only to rebuild sample.npz."""
from pathlib import Path
import json,hashlib,csv
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/rise-stance-handoff'
K=['online_standing_transfer','walk_stance_route']
R=['selected-first','selected-repeat']
def checked(path,sha):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha,path
    return path

def extract():
    nodes=json.loads((ROOT/'project.json').read_bytes())['goal_execution']
    with (OUT.parent/'walk-stance-route/rise.csv').open(encoding='utf-8-sig') as f:
        holds={(v['source'],v['role'],int(v['world'])):int(v['passed']) for v in csv.DictReader(f)}
    rows=[]
    for key in K:
        node=nodes[key]
        cfg,ledger=[json.loads(checked(ROOT/node[name],node[name+'_sha256']).read_bytes()) for name in ('protocol','collection')]
        base=ROOT/cfg['record']
        assert cfg['environment']['seed']==1257
        for role in R:
            sub=base/role
            branch=ledger['branches'][role]
            hand=json.loads(checked(sub/'pivot-journal/live-standing-handoffs.json',branch['handoff_sha256']).read_bytes())
            events={h['world']:h['control'] for h in hand}
            worlds=sorted(set(events)|{404,439,672})
            assert len(events)==len(hand)
            parts=[]
            for chunk in branch['chunks']:
                if chunk['first']>550:break
                with np.load(checked(sub/chunk['file'],chunk['sha256'])) as z:
                    assert np.array_equal(z['control'],np.arange(chunk['first'],chunk['last']+1))
                    parts.append({k:z[k][:,worlds] for k in ('quaternion','height','angular_velocity','original_feet','head_contact','qpos')})
            data={k:np.concatenate([v[k] for v in parts])[:450] for k in parts[0]}
            data['joint']=data.pop('qpos')[:,:,ledger['qpos_joint_addresses']]
            with np.load(checked(sub/'pre-roll-standing.npz',branch['standing_sha256'])) as z:
                data['target']=z['actual_target'][1:451,worlds]
            with np.load(checked(sub/'pivot-journal/measured-targets.npz',branch['measured-targets.npz'])) as z:
                for i,w in enumerate(worlds):
                    if w in events:
                        match=(z['world']==w)&(z['control']==events[w])
                        np.testing.assert_allclose(z['target'][match][0],data['target'][events[w]-101,i],atol=2e-5)
                    rows.append(dict(world=w,source=key,role=role,entry=events.get(w,-1),passed=holds[key,role,w],
                                     **{name:value[:,i] for name,value in data.items()}))
    np.savez_compressed(OUT/'sample.npz',names=cfg["walking"]["joint_names"],**{k:np.asarray([row[k] for row in rows]) for k in rows[0]})
    print(len(rows),'trajectories including one direct rise')
if __name__=='__main__':extract()
