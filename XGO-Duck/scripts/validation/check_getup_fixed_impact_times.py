"""At a fixed 1% body-weight threshold, score first left load for every fixed case."""
import argparse
import csv
from pathlib import Path
import numpy as np
from analyze_getup_release_turn import ROOT,read,sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    project=read(ROOT/'project.json')
    rows=[]
    for trial in ['getup_neck_order','getup_left_impact_observer_retry']:
        n=project['goal_execution'][trial]
        path=ROOT/n['collection']
        assert sha(path)==n['collection_sha256']
        raw=read(path)
        report=read(ROOT/n['result'])
        for role,b in raw['branches'].items():
            native=path.parent/role/'native-load-torque.npz'
            assert sha(native)==b['native_sha256']
            poses=np.load(path.parent/role/'release-poses.npz')['poses']
            with np.load(native) as z:
                mask=(z['control']>=100)&(z['control']<113)
                assert np.allclose(z['dt'][mask],.002) and sum(mask)==130
                force=z['load_bw'][mask,: ,2]
                for w in n['worlds']:
                    series=force[:,list(z['worlds']).index(w)]
                    hits=np.flatnonzero(series>.01)
                    rows.append(dict(trial=trial,branch=role,scene=w,landed_pose=poses[w],
                                     left_over_1pct_bw_ms=(int(hits[0])+1)*2 if len(hits) else '',
                                     entered=int(w in report['roles'][role]['focus'])))
    with (args.out/'fixed-eight.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    main()
