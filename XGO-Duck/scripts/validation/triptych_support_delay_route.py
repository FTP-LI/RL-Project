"""Save the first release at the same clock in three left-turn assignments."""
import csv,json,hashlib
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/support-delay-route'
src=root/'records/evaluations/support-delay-route'
ids=[649,774,885]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def export():
    import angles_support_delay_route as angles
    source=src/'selected-first'
    poses=[];receipts={}
    for file in ['trace-0501-0600.npz','trace-0601-0700.npz']:
        p=source/file
        receipts[file]=sha(p)
        with np.load(p) as z:
            poses.append(z['qpos'][(z['control']>=600)&(z['control']<=658)][:,ids])
    pose=np.concatenate(poses)
    assert pose.shape==(59,3,21)
    score=angles.run(src.name,'selected-first',True)
    values=np.array([[[x['grounded'],x['angle'],x['effective'],x['no_contact']] for x in score if x['world']==w and x['k']<=658] for w in ids])
    np.savez_compressed(out/'roll-poses.npz',worlds=ids,qpos=pose,values=values)
    (out/'roll-index.json').write_text(json.dumps(receipts,indent=2)+'\n')
def verify():
    with np.load(out/'roll-poses.npz') as z:
        a=z['values'];assert z['worlds'].tolist()==ids
    if (src/'collection.json').exists():
        chunks=json.loads((src/'collection.json').read_bytes())['branches']['selected-first']['chunks']
        signed={x['file']:x['sha256'] for x in chunks}
        for k,h in json.loads((out/'roll-index.json').read_bytes()).items():assert signed[k]==h
    with (out/'angles.csv').open() as f:rows=list(csv.DictReader(f))
    for j,w in enumerate(ids):
        data=[z for z in rows if z['role']=='selected-first' and int(z['world'])==w]
        v=np.array([[float(z[k]) for k in ['grounded','angle','effective','no_contact']] for z in data])
        np.testing.assert_allclose(a[j,:len(data)],v,atol=1e-7)
        assert np.argmax(a[j,:,2])+600==int(data[-1]['k'])
    index=json.loads((out/'roll-film.json').read_bytes())
    assert sha(out/'roll.mp4')==index['sha256'] and sha(out/'roll-poses.npz')==index['source']
    print('Verified roll clip receipt and three effective angle maxima')
if __name__=='__main__':
    import sys
    if '--export' in sys.argv:export()
    else:verify()
