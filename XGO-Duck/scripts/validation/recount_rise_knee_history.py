"""Verify the archived targets without installing a simulator."""
import csv, json, math
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/rise-knee-history'
def main():
    opts=json.loads((ROOT/'configs/experiments/rise_knee_history.json').read_bytes())
    groups=defaultdict(list)
    with (OUT/'history.csv').open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            groups[row['role'],int(row['world'])].append({k:float(v) if v else None for k,v in row.items() if k!='role'})
    assert set(groups)=={(r,w) for r in opts['roles'] for w in opts['worlds']}
    with (OUT.parent/'rise-knee-reversal/delivery.csv').open(encoding='utf8') as f:
        saved={(r['role'],int(r['world']),int(r['k'])):r for r in csv.DictReader(f)}
    tol=opts['verify_tolerance_rad']
    result=[]
    for (role,w),u in groups.items():
        assert [x['dt'] for x in u]==list(range(61))
        for t,x in enumerate(u):
            assert x['k']==u[0]['entry']+t
            if t:
                assert abs(u[t-1]['target']-x['prior'])<tol
                assert abs(x['left_memory_target']-(x['prior'] if x['replace'] else u[t-1]['left_raw']))<tol
            if w in (404,439):
                r=saved[role,w,int(x['k'])]
                assert all(abs(x[key]-float(r[key]))<tol for key in ['target','prior','measured'])
            assert abs(x['target']-x['prior'])<.04+tol
            gap=lambda y,s: abs(y[s+'_raw']-y['target' if s=='left' else 'right_target'])
            replace=t>=27 and any(all(gap(u[i],s)-gap(u[i-1],s)>.04 for i in (t-2,t-1)) for s in ['left','right'])
            assert replace==x['replace']
            if not replace:assert x['left_raw']==x['left_raw_kept']
            if t<24:assert x['limited'] is None;continue
            def issue(y,p):
                clipped=max(-math.pi/2,min(y,math.pi/2))
                return max(p-.04,min(clipped,p+.04))
            assert abs(issue(x['left_raw'],x['prior'])-x['limited'])<tol
            assert abs(x['limited']-x['target'])<tol
            assert abs(issue(x['left_raw_kept'],x['prior'])-x['limited_kept'])<tol
            assert abs(issue(x['right_raw'],u[t-1]['right_target'])-x['right_limited'])<tol
            assert abs(x['right_limited']-x['right_target'])<tol
        swaps=[int(x['dt']) for x in u if x['replace']]
        effects=[i for i in swaps if abs(u[i]['limited']-u[i]['limited_kept'])>tol]
        result.append(dict(role=role,world=w,entry=int(u[0]['entry']),raw24=u[24]['left_raw'],target24=u[24]['target'],
            swaps=swaps,changed_left=effects))
        print(role,w,swaps[:1],effects)
    if (OUT/'summary.json').exists():
        assert json.loads((OUT/'summary.json').read_bytes())==result
    print('PASS | 549 rows | 333 paired knee commands |',sum(len(v['swaps']) for v in result),'swaps |',sum(len(v['changed_left']) for v in result),'left changes')
    return result
if __name__=='__main__':main()
