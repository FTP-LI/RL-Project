"""Verify handoff-relative separation against the three archived outcome tables."""
from pathlib import Path
import csv,json
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/rise-trunk-axes'
def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def gap(rows,key):
    good=[float(r[key]) for r in rows if r['complete']=='1']
    bad=[float(r[key]) for r in rows if r['complete']=='0']
    return max(0,min(good)-max(bad))-max(0,min(bad)-max(good))
def main():
    cfg=json.loads((ROOT/'configs/experiments/rise_trunk_axes.json').read_bytes())
    sources=cfg['sources']
    scores={(stage,r['role'],r['world']):r for stage in sources for r in read(OUT.parent/stage/'worlds.csv')}
    data=read(OUT/'axes.csv')
    seen=set()
    for row in data:
        k=row['run'],row['role'],row['world']
        assert k in scores and row['role'] in cfg['roles'] and int(row['world']) in cfg['worlds']
        saved=scores[k]
        assert saved['actual']==saved['requested']=='supine'
        assert saved['complete']==row['complete'] and saved['entry']==row['entry'] and not int(saved.get('changed','0'))
        t=int(row['dt'])
        assert (k,t) not in seen and cfg['first']<=t<=cfg['last'] and int(row['k'])==int(row['entry'])+t
        seen.add((k,t))
    assert len(data)==630
    scopes={'404':lambda r:r['run'] in cfg['fit'] and r['world']=='404',
            '404+439':lambda r:r['run'] in cfg['fit'] and r['world']!='677',
            'original':lambda r:r['run'] in cfg['fit'],
            'repeat':lambda r:r['run']==cfg['check'],'combined':lambda r:True}
    findings={}
    for name,fn in scopes.items():
        rows=[r for r in data if fn(r)]
        reports={}
        for key in ('wx','wy','wz','sx','sy','sz'):
            gs={dt:gap([r for r in rows if int(r['dt'])==dt],key) for dt in range(-10,19)}
            steps={dt:v for dt,v in gs.items() if abs(v)>=cfg['minimum_rad_s']}
            spans=[]
            for first,last in [(-10,-1),(0,18)]:
                for start in range(first,last-1):
                    seg=[gs[t] for t in range(start,start+3)]
                    if min(seg)>=.05 or max(seg)<=-.05:
                        spans.append(start);break
            reports[key]={'start':spans,'gaps':{str(i):round(x,6) for i,x in gs.items()}}
            if spans or name=='combined':print(name,key,'sustained',spans,'single',list(steps))
        findings[name]=reports
    at8=[r for r in data if r['dt']=='8']
    assert all(x['left']==x['right']=='1' and x['head']=='0' for x in at8)
    for grade in ('1','0'):
        for axis in ('sy','wy'):
            values=[float(x[axis]) for x in at8 if x['complete']==grade]
            print('complete',grade,axis,len(values),min(values),max(values))
    if (OUT/'separation.json').exists():assert json.loads((OUT/'separation.json').read_bytes())==findings
    config=json.loads((ROOT/'records/experiments/rise-trunk-axes/transfer.json').read_bytes())
    original=[r for r in at8 if r['run'] in cfg['fit']]
    middle=.5*(min(float(x['sy']) for x in original if x['complete']=='1')+max(float(x['sy']) for x in original if x['complete']=='0'))
    assert abs(middle-config['threshold'])<1e-8
    for file in ['transfer.csv','nominal.csv']:
        if file=='nominal.csv' and not (OUT/file).exists():continue
        test=read(OUT/file)
        if file=='transfer.csv':assert len(test)==43
        for run in sorted({z['run'] for z in test}):
            a=[x for x in test if x['run']==run]
            assert len(set((x['world'],x['role']) for x in a))==len(a)
            for z in a:
                assert int(z['entry'])+8==int(z['k'])
                assert int(z['flag'])==(float(z['sy'])<middle)
                assert int(z['complete'])==all(int(z[k]) for k in ('timely','terminal','roll'))
            for focus in [False,True]:
                b=[x for x in a if not focus or int(x['world']) in cfg['worlds']]
                print(run,'focus' if focus else 'all',len(b),'missed',sum(x['flag']==x['complete']=='0' for x in b),'false alarms',sum(x['flag']==x['complete']=='1' for x in b))
    print('PASS | 18 original traces | 630 samples | 3 axes | physical and sensed')
    return findings
if __name__=='__main__':main()
