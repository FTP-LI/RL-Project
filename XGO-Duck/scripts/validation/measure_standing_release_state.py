"""Audit the first ten steps after the same release in two independent processes."""
from pathlib import Path
import numpy as np,hashlib,csv,json
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/standing-release-state'
def main():
    g=json.loads((ROOT/'project.json').read_bytes())['goal_execution']
    records=[];arrays={};details={};ticks=[]
    for mode in ['save','readback']:
        entry=g['standing_release_state_'+mode]
        src=ROOT/entry['collection']
        assert hashlib.sha256(src.read_bytes()).hexdigest()==entry['collection_sha256']
        data=json.loads(src.read_bytes())
        assert data['status']=='collected' and data['actor_weights_unchanged']
        for role,branch in data['branches'].items():
            item,=branch['chunks']
            path=src.parent/role/item['file']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
            label=mode+'-'+role
            target=src.parent/role/'first-target-0100.npz'
            record,=[x for x in branch['boundaries'] if x['control']==100]
            assert hashlib.sha256(target.read_bytes()).hexdigest()==record['sha256']
            with np.load(target) as f:
                if not ticks:reference=dict(f)
                for k in reference:
                    if k!='motor':np.testing.assert_array_equal(f[k],reference[k])
                for i,x in enumerate(abs(f['motor']-reference['motor'])):
                    ticks.append(dict(run=label,motor_tick=i+1,worlds_changed=int((x.max(-1)>0).sum()),max_abs=float(x.max())))
            details[label]=item['sha256']
            with np.load(path) as f:
                assert np.array_equal(f['control'],np.arange(101,111))
                arrays[label]={k:f[k] for k in ['qpos','qvel','original_feet']}
    baseline=arrays['save-selected-first']
    for label,arr in list(arrays.items())[1:]:
        for i in range(10):
            d={k:np.abs(arr[k][i].astype(float)-v[i]).max(-1) for k,v in baseline.items()}
            records.append(dict(compared=label,k=101+i,**{k+'_changed':int((v!=0).sum()) for k,v in d.items()},
                                qpos_absmax=float(d['qpos'].max()),qvel_absmax=float(d['qvel'].max())))
    with (OUT/'after-release.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    with (OUT/'motor.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=ticks[0]);w.writeheader();w.writerows(ticks)
    (OUT/'trace-hashes.json').write_text(json.dumps(details,indent=2))
    for e in records[::10]:print(e)
if __name__=='__main__':main()
