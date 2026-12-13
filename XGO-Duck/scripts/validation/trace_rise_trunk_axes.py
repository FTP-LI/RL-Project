"""Align measured base rates with the angular velocity actually supplied to the actor."""
import csv
import numpy as np
from review_standing_transfer_repeatability import source,verified,motor,read,table,ROOT,window

OUT=ROOT/'records/reports/rise-trunk-axes'
def main():
    opts=read(ROOT/'configs/experiments/rise_trunk_axes.json')
    rows=[]
    first_x=first_y=state=None
    for run,digest in opts['sources'].items():
        d,c,cfg,proof=source(run)
        verified(d/'collection.json',digest)
        if state is None:state=proof
        assert state==proof
        with (OUT.parent/run/'worlds.csv').open(encoding='utf8') as f:
            scores={(r['role'],int(r['world'])):r for r in csv.DictReader(f)}
        for role in opts['roles']:
            folder=d/role;b=c['branches'][role]
            assert c['early_restore'][role]==dict(physical=proof['proof'],planner=proof['memory'])
            log=read(verified(folder/'pivot-journal/dwell-events.json',b['dwell-events.json']))
            y,x=motor(folder,b)
            if first_x is None:first_x=x[230].copy();first_y=y[230].copy()
            np.testing.assert_array_equal(first_x,x[230]);np.testing.assert_array_equal(first_y,y[230])
            t=window(folder,b,331,400)
            for w in opts['worlds']:
                label=scores[role,w]
                assert label['requested']==label['actual']=='supine'
                entry,=[v['control'] for v in log[str(w)] if v['entry']]
                assert entry==int(label['entry'])
                assert not any('delivered' in v for v in log[str(w)])
                for dt in range(opts['first'],opts['last']+1):
                    k=entry+dt;j=k-331
                    assert 0<=j<len(t['control']) and t['control'][j]==k
                    v=t['qvel'][j,w,3:6]
                    s=x[k-100,w,:3]
                    feet=t['original_feet'][j,w]
                    rows.append(dict(run=run,role=role,world=w,complete=label['complete'],entry=entry,k=k,dt=dt,
                        head=int(t['head_contact'][j,w]),left=int(feet[0]),right=int(feet[1]),
                        wx=v[0],wy=v[1],wz=v[2],sx=s[0],sy=s[1],sz=s[2]))
            print(run,role,len(rows),flush=True)
    table(OUT/'axes.csv',rows)
if __name__=='__main__':main()
