"""Compare pre-step controller fields and post-step states without treating k175 history as restored state."""
from pathlib import Path
import numpy as np,json,hashlib,csv
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-restore-boundary'
cfg=json.loads((root/'configs/experiments/rise_restore_boundary.json').read_bytes())
def verify(f,h):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h
    return f
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
for path,h in cfg['source'].items():verify(root/path,h)
rows=[];detail=[];proof=[];hashes=[]
for name in cfg['groups']:
    folder=root/'records/evaluations'/name
    meta=json.loads((folder/'collection.json').read_bytes())
    pair=[]
    for role in cfg['arms']:
        proof.append(meta['early_restore'][role])
        loc=folder/role
        b=meta['branches'][role]
        data={}
        with np.load(verify(loc/'pre-roll-standing.npz',b['standing_sha256'])) as z:
            assert z['actual_target'].shape==(500,896,14)
            for key in ['mode','actor_input','raw','actual_target']:
                data['input175_'+key]=z[key][75].copy()
        with np.load(verify(loc/'endpoint-contact.npz',b['contact_sha256'])) as z:
            assert z['control'][176]==176
            for key in ['constraint_points','fresh','cached']:data['state176_'+key]=z[key][176].copy()
        block=next(x for x in b['chunks'] if x['first']<=176<=x['last'])
        with np.load(verify(loc/block['file'],block['sha256'])) as z:
            for k in (175,176):
                i=np.flatnonzero(z['control']==k)
                if not len(i):continue
                for key in ['qpos','qvel','angular_velocity']:
                    data[('history175_' if k==175 else 'state176_')+key]=z[key][i[0]].copy()
        pair.append(data)
        for key,t in data.items():
            hashes.append(dict(group=name,role=role,signal=key,sha256=hashlib.sha256(t.tobytes()).hexdigest()))
    for key,arr in pair[0].items():
        diff=abs(arr.astype(float)-pair[1][key].astype(float)).reshape(896,-1)
        assert np.isfinite(diff).all()
        m=diff.max(axis=1)
        rows.append(dict(group=name,signal=key,different=int((m>0).sum()),over=int((m>2e-5).sum()),maximum=m.max()))
        for w in cfg['fixed']:
            ix=diff[w].argmax()
            detail.append(dict(group=name,signal=key,world=w,component=ix,first=float(arr.reshape(896,-1)[w,ix]),repeat=float(pair[1][key].reshape(896,-1)[w,ix]),delta=m[w]))
assert len(proof)==6 and all(v==proof[0] for v in proof)
save('pairs.csv',rows);save('fixed.csv',detail);save('digests.csv',hashes)
print(len(rows),len(detail),len(hashes))
