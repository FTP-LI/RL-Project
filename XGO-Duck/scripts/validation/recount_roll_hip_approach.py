"""Check paired hip inputs, contact, effective rotation and clip with Python alone."""
from pathlib import Path
import csv, hashlib, json, statistics
base=Path(__file__).resolve().parents[2]/'records/reports/roll-hip-approach'
def read(name):
    with (base/(name+'.csv')).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def load(name):return json.loads((base/(name+'.json')).read_bytes())
def main():
    outcome=load('decision')
    raw=read('worlds')
    stats=read('summary')
    assert len(raw)==5331 and len(stats)==30
    for role,n,m in [('selected-first',889,381),('selected-repeat',888,382)]:
        results=outcome['roles'][role]
        evidence=list(results['proof'].values())
        assert len(evidence)==3 and all(x['snapshot']==evidence[0]['snapshot'] and x['solver']==820 for x in evidence)
        assert evidence[0]['snapshot']['physical']['fields']==346
        arms=['control-a','control-b','approach']
        groups=[{int(x['world']):x for x in raw if x['role']==role and x['arm']==arm} for arm in arms]
        a,b,c=groups
        assert len(a)==n and a.keys()==b.keys()==c.keys()
        assert sum(int(x['exposed']) for x in a.values())==m
        for k in a:
            on=int(a[k]['exposed'])
            for row in (a[k],b[k],c[k]):
                assert on==int(row['exposed'])==(float(row['speed639'])>9)
                assert row['speed639']==a[k]['speed639'] and float(row['depth_mm'])<=5
            for field,delta in [('left',-.02),('right',.02)]:
                assert a[k][field]==b[k][field]
                assert abs(float(c[k][field])-float(a[k][field])-delta*on)<1e-6
        ok={}
        for group,func in [('all',lambda x:True),('exposed',lambda x:int(x['exposed'])),('forward',lambda x:int(x['forward'])),('other',lambda x:not int(x['exposed'])),('exposed_forward',lambda x:int(x['exposed']) and int(x['forward']))]:
            totals=[]
            for arm,worlds in zip(arms,groups):
                subset=[x for x in worlds.values() if func(x)]
                row,=[x for x in stats if x['role']==role and x['arm']==arm and x['group']==group]
                assert len(subset)==int(row['n'])
                done,contact=[sum(int(x[f]) for x in subset) for f in ('done','contact643')]
                loss=statistics.mean(float(x['miss642_646']) for x in subset)
                assert done==int(row['done']) and contact==int(row['contact643']) and abs(loss-float(row['miss642_646']))<1e-6
                totals.append((done,contact,loss))
            if group in ['all','forward','exposed']:
                (da,ca,la),(db,cb,lb),(dc,cc,lc)=totals
                ok[group+'_done']=dc>=max(da,db)
                if group!='forward':
                    ok[group+'_contact']=cc>max(ca,cb)
                    ok[group+'_lost']=lc<min(la,lb)
                print(role,group,[(d,g,round(v,3)) for d,g,v in totals])
        assert ok==results['checks'] and results['passed']==all(ok.values())
    video=load('clip')
    assert video['steps']==list(range(639,701)) and video['frames']==62
    assert hashlib.sha256((base/'support.mp4').read_bytes()).hexdigest()==video['sha256']
    assert outcome['passed']==all(x['passed'] for x in outcome['roles'].values())==False
    print('PASS | 5331 paired records | retain original control | 0 updates')
if __name__=='__main__':main()
