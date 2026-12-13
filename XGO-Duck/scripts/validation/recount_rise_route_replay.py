"""Recount posture tables, paired successes, missing cases, and retained clip."""
import csv,json,hashlib
from pathlib import Path
p=Path(__file__).resolve().parents[2]/"records/reports/rise-route-replay"
def rows(name):
    with (p/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
def main():
    decision=json.loads((p/"comparison.json").read_bytes())
    fields=['timely','terminal','roll','complete']
    cases=rows('worlds.csv')
    assert len(cases)==1792
    stats=rows('postures.csv')
    assert len(stats)==16
    def counts(items):return {field:sum(int(i[field]) for i in items) for field in fields}
    fixed={152,176,223,297,404,428,439,677}
    sets=[]
    for arm in decision['arms']:
        a=[v for v in cases if v['role']==arm['role']]
        assert len(a)==896 and set(int(v['world']) for v in a)==set(range(896))
        assert all(int(i['complete'])==int(i['timely'])*int(i['terminal'])*int(i['roll']) for i in a)
        assert [int(i['world']) for i in a if i['planned']=='1']==decision['planned']
        s={int(i['world']) for i in a if i['complete']=='1'}
        sets.append(s)
        assert sorted(fixed-s)==arm['missing']
        assert all(arm[field]==value for field,value in counts(a).items())
        for basis in ('requested','actual'):
            for pose in set(i[basis] for i in a):
                take=[i for i in a if i[basis]==pose]
                row,=[r for r in stats if r['role']==arm['role'] and r['basis']==basis and r['pose']==pose]
                assert len(take)==int(row['total'])
                assert all(int(row[field])==value for field,value in counts(take).items())
        print(arm['role'],counts(a),arm['missing'])
    assert sorted(fixed-sets[0]-sets[1])==decision['shared_omissions']
    assert sorted(sets[0]^sets[1])==decision['discordant']
    clip=json.loads((p/'clip.json').read_bytes())
    assert hashlib.sha256((p/'handoff.mp4').read_bytes()).hexdigest()==clip['sha256']
    assert clip['frames']==len(clip['steps']) and clip['steps'][-1]==550
    print('PASS | 1792 cases | 16 pose groups |',clip['frames'],'frames | shared omissions',decision['shared_omissions'])
if __name__=='__main__':main()
