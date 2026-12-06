"""Compare fixed pairs over the common 400 ms window, using actual motor-step times."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
folder=ROOT/'records/evaluations/roll-entry-response'
report=ROOT/'records/reports/roll-entry-response'
source=ROOT/'records/reports/getup-guidance-full-route'


def main():
    local=(folder/'collection.json').is_file() and (folder/'entry-response.npz').is_file()
    raw=json.loads(((folder/'collection.json') if local else (report/'collection-meta.json')).read_bytes())
    archive=(folder if local else report)/'entry-response.npz'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==raw['entry_response_sha256']
    pairs=list(csv.DictReader((source/'roll-loss-pairs.csv').open()))
    with np.load(archive,allow_pickle=False) as f:
        data=dict(f)
    order=list(data['joint_names'])
    addresses=raw['qpos_joint_addresses']
    worlds=data['worlds'].tolist()
    rows=[]
    for row in pairs:
        role=row['role'];mask=data['role']==role
        m=worlds.index(int(row['miss']));s=worlds.index(int(row['matched']))
        t=data['time'][mask,m]
        assert np.all(np.diff(t)>0)
        dt=float(np.median(np.diff(t)));ms=1000*(t-t[0]+dt)
        assert len(t)==400 and np.allclose(np.diff(t),.001,atol=2e-6)
        assert list(np.unique(data['control'][mask],return_counts=True)[1])==[20]*20
        def difference(key,col):
            x=data[key][mask]
            return x[:,s,col]-x[:,m,col]
        for variable,delta,threshold,unit in [
            *[(joint+' '+metric,difference(key,addresses[order.index(joint)] if key=='qpos' else order.index(joint)),threshold,unit)
              for joint in ('left_knee','neck_pitch','head_pitch')
              for metric,key,threshold,unit in [('target','target',.02,'rad'),('angle','qpos',.02,'rad'),('torque','torque',.05,'Nm')]],
            *[(body+' load',difference('load_bw',i),.1,'BW') for i,body in enumerate(data['load_channels'])]]:
            hits=np.flatnonzero((abs(delta[:-1])>=threshold)&(abs(delta[1:])>=threshold)&(np.sign(delta[:-1])==np.sign(delta[1:])))
            i=int(hits[0]) if len(hits) else None
            rows.append(dict(role=role,miss=row['miss'],matched=row['matched'],signal=variable,threshold=threshold,unit=unit,
                first_ms=round(float(ms[i]),2) if i is not None else '',reference_minus_miss=float(delta[i]) if i is not None else '',
                peak_abs_difference=float(abs(delta).max())))
    with (report/'response-onsets.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print('Checked',len(pairs),'pairs and',len(rows),'channel comparisons')
    for row in rows:
        if row['miss']=='103':
            print(row['role'],row['signal'],row['first_ms'],row['reference_minus_miss'])


if __name__=='__main__':
    main()
