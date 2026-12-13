"""Read the switch evidence and verify all four histories on a clean checkout."""
import csv,json,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parents[2]/'records/reports/roll-switch-support'
def rows(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def main():
    data=rows('cases');timeline=rows('timeline')
    proof=json.loads((OUT/'receipt.json').read_bytes())
    start=proof['proof']['timer-a']['snapshot']
    assert all(v['snapshot']==start and v['solver']==1300 for v in proof['proof'].values())
    assert (start==proof['historical'])==proof['same_snapshot']
    assert start['physical']['fields']==346 and start['physical']['counters']==[685,3425]
    assert [int(s['k']) for s in timeline if s['arm']=='prefix']==list(range(660,686))
    for label in ('historical','timer-a','timer-b','event'):
        group=[x for x in data if x['arm']==label]
        eligible=[x for x in group if int(x['early'])]
        assert len(group)==len(set(x['world'] for x in group))
        trace=[s for s in timeline if s['arm']==label]
        assert [int(s['k']) for s in trace]==list(range(686,816))
        if label!='historical':
            assert sum(s['left_bw']!='' and s['right_bw']!='' for s in trace)==20
        row,=[x for x in group if x['world']=='782']
        assert int(trace[-1]['dwell'])==int(row['dwell'])
        assert sum(s['left']=='0' or s['right']=='0' for s in trace)==int(row['off'])
        print(label,'completed',sum(int(x['landed']) for x in eligible),'of',len(eligible),'case 782 gaps',row['off'],'dwell',row['dwell'])
    support=rows('support')
    assert len(support)==3*3*156
    clip=json.loads((OUT/'clip.json').read_bytes())
    assert clip['frames']==len(clip['steps']) and hashlib.sha256((OUT/'support.mp4').read_bytes()).hexdigest()==clip['sha256']
    for w in clip['worlds']:
        for arm in clip['arms']:
            a=[x for x in support if x['arm']==arm and int(x['world'])==w]
            assert [int(x['k']) for x in a]==list(range(660,816))
            b,=[x for x in data if x['arm']==arm and int(x['world'])==w]
            assert sum(row['left']=='0' or row['right']=='0' for row in a[26:])==int(b['off'])
            assert max(int(x['dwell']) for x in a[26:])==int(b['best'])
            assert int(b['landed'])==(int(b['best'])>=100)
            assert all(x['left_bw'] and x['right_bw'] for x in a[26:46])
            print(arm,w,'best',b['best'],'off',b['off'])
    print('PASS | same branch point for all three new runs | historical state identical:',proof['same_snapshot'])
if __name__=='__main__':main()
