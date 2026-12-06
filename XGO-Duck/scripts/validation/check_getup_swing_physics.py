"""Check the 2ms solved right-foot loads surrounding a two-frame airborne decision."""
import csv
import json
import numpy as np
from check_getup_35_transfer import ROOT,checked
from verify_getup_rebound import save


def main():
    out=ROOT/'records/reports/getup-swing-step';out.mkdir(exist_ok=True)
    source=ROOT/'records/reports/getup-official-retry'
    with (source/'swing-reach.csv').open() as f:hits=[r for r in csv.DictReader(f) if r['first_air_pair_ms']]
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_official_retry']
    path=checked(ROOT/node['collection'],node['collection_sha256'])
    raw=json.loads(path.read_bytes());rows=[]
    for role in ('original-first','original-repeat'):
        b=raw['branches'][role];sub=path.parent/role
        with np.load(checked(sub/'native-load-torque.npz',b['native_sha256'])) as z:
            force=z['load_bw'][:,:,3];ids=z['worlds'];dt=z['dt'];controls=z['control']
        assert np.allclose(dt,.002)
        np.testing.assert_array_equal(controls,np.repeat(np.arange(100,160),10))
        for h in hits:
            if h['role']!=role:continue
            w=int(h['scene']);ms=int(h['first_air_pair_ms'])
            col=np.flatnonzero(ids==w).item();i=ms//2-1
            next_load=np.flatnonzero(force[i+1:,col]>.001)
            earlier_load=np.flatnonzero(force[i-10:,col]>.001)
            rows.append(dict(first_frame_until_load_ms=2*int(earlier_load[0]) if len(earlier_load) else '',role=role,scene=w,decision_ms=ms,load_at_decision_bw=force[i,col],
                max_load_between_frames_bw=max(force[i-10:i+1,col]),
                until_next_load_ms=2*(1+int(next_load[0])) if len(next_load) else '',
                forward_reach_mm=h['forward_mm']))
    save(out,'contact-window.csv',rows)
    print('checked',len(rows),'events')


if __name__=='__main__':main()
