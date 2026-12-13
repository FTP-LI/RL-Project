"""Recheck admission gates and the example signal directly from compact public evidence."""
import csv,json,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parents[2]/'records/reports/roll-velocity-delay'
def rows(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as fh:return list(csv.DictReader(fh))
def main():
    proof=json.loads((OUT/'evidence.json').read_bytes())
    summary=rows('summary');packets=rows('packets');groups=rows('admission');timing=rows('timing')
    protected=rows('protected') if (OUT/'protected.csv').exists() else []
    for role in sorted(set(x['role'] for x in summary)):
        marks={};start=set()
        for t in (x for x in summary if x['role']==role):
            arm=t['arm']
            def select(data):return [x for x in data if x['role']==role and x['arm']==arm]
            receipt=proof[role+'_'+arm]
            start.add(receipt['snapshot'])
            p=select(packets);assert int(p[0]['k'])==600 and int(p[0]['changed'])==0
            assert int(p[0]['active'])==int(t['entered'])
            if arm=='extra':
                assert int(p[1]['changed'])==int(t['entered'])
            else:assert all(int(x['changed'])==0 for x in p)
            for prev,cur in zip(p,p[1:]):
                if cur['active196']=='1':
                    assert float(cur['v196_sent'])==float((prev if arm=='extra' else cur)['v196_in'])
            ts=select(timing)
            assert [int(x['k']) for x in ts]==list(range(601,int(t['last'])+1))
            assert max(float(x['peak_depth_mm']) for x in ts)<=5.000001
            if receipt['finished']:
                assert t['last']=='1125' and not select(protected)
                g={x['command']:int(x['admitted']) for x in select(groups)}
                assert len(g)==7 and sum(g.values())==int(t['ready'])
                marks[arm]=(int(t['ready']),g,int(t['roll_complete']))
                print(role,arm,t['ready'],g)
            else:
                assert t['ready']==t['roll_complete']=='' and not select(groups)
                bad=select(protected)
                assert bad and all(float(x['depth_mm'])>5 and int(x['k'])==int(t['last'])+1 for x in bad)
                print(role,arm,'guard at',bad[0]['k'],len(bad))
        assert len(start)==1
        extend=False
        if len(marks)==3:
            a,b,x=[marks[k] for k in ('baseline-a','baseline-b','extra')]
            extend=x[0]>=max(a[0],b[0]) and x[2]>=812 and all(x[1][k]>=max(122,a[1][k],b[1][k]) for k in x[1])
        assert proof[role+'_extended']==extend
    pairs=rows('pairs')
    assert len(pairs)==896
    a,b,x=[{int(r['world']) for r in pairs if int(r[field])} for field in ('baseline_a','baseline_b','extra')]
    assert [len(a),len(b),len(x),len(a^b),len(x-(a|b)),len((a&b)-x)]==[867,876,873,29,1,13]
    video=json.loads((OUT/'clip.json').read_bytes())
    assert video['frames']==len(video['steps']) and video['sha256']==hashlib.sha256((OUT/'delay.mp4').read_bytes()).hexdigest()
    print('PASS | velocity delay checked | first entry extension:',proof['selected-first_extended'])
if __name__=='__main__':main()
