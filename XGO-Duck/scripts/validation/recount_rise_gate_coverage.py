"""Audit eligibility for the fixed-eight recovery gate within each historical comparison."""
import csv,json,sys,hashlib,io
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-gate-coverage'
config=json.loads((root/'configs/experiments/rise_gate_coverage.json').read_bytes())
fixed=set(config['fixed'])
assert fixed=={152,176,223,297,404,428,439,677}
def text(path):
    source=(root/path).read_text(encoding='utf8')
    assert hashlib.sha256(source.encode()).hexdigest()==config['source'][str(path.as_posix())]
    return source
def ids(group):return ' '.join(str(z) for z in sorted(group))
def save(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
    path=out/name
    if '--write' in sys.argv:path.write_text(buf.getvalue(),encoding='utf8',newline='')
    assert path.read_text(encoding='utf8')==buf.getvalue()
summary=[];cases=[];count=0;postures=0
for f in config['source']:
    if not f.endswith('worlds.csv'):continue
    folder=Path(f).parent
    meta=json.loads(text(folder/'comparison.json'))
    rows=list(csv.DictReader(text(Path(f)).splitlines()))
    stats=list(csv.DictReader(text(folder/'postures.csv').splitlines()))
    roles=[a['role'] for a in meta['arms']]
    assert roles[:2]==['selected-first','selected-repeat']
    assert len(rows)==len(roles)*896 and len(stats)==len(roles)*8
    count+=len(rows);postures+=len(stats)
    by={};scores={}
    for arm in meta['arms']:
        role=arm['role']
        data={int(x['world']):x for x in rows if x['role']==role}
        assert set(data)==set(range(896)) and {w for w,x in data.items() if x['fixed']=='1'}==fixed
        for x in data.values():
            assert int(x['complete'])==int(all(int(x[k])==1 for k in ('timely','terminal','roll')))
        by[role]={w for w,x in data.items() if int(x['complete'])}
        assert len(by[role])==arm['complete']
        scores[role]={}
        for line in stats:
            if line['role']!=role:continue
            key=(line['basis'],line['pose'])
            keep=[x for x in data.values() if x[key[0]]==key[1]]
            assert len(keep)==int(line['total'])>0
            for item in ['timely','terminal','roll','complete']:
                assert sum(int(x[item]) for x in keep)==int(line[item])
            scores[role][key]=(int(line['complete']),len(keep))
        assert set(scores[role])=={(b,p) for b in ['actual','requested'] for p in ['supine','prone','left-side','right-side']}
    a,b=roles[:2]
    shared=fixed-by[a]-by[b]
    assert sorted(shared)==meta['shared_omissions']
    candidate=roles[-1] if len(roles)>2 else None
    changed=set(meta.get('changed',[]))
    gains=set();loss=[];lost=set()
    if candidate:
        gains=shared&by[candidate]&changed
        assert sorted(gains)==meta['gains'],(folder,gains,meta['gains'])
        lost=(by[a]&by[b])-by[candidate]
        for key,(n,total) in scores[candidate].items():
            assert total==scores[a][key][1]==scores[b][key][1]
            if n<max(scores[a][key][0],scores[b][key][0]) or n/total<.95:loss.append(list(key))
        assert sorted(loss)==sorted(meta['posture_losses']),(folder,loss,meta['posture_losses'])
    summary.append(dict(source=folder.name,physical=meta['physical'],memory=meta['memory'],
        first=len(by[a]),repeat=len(by[b]),shared=ids(shared),ceiling=len(shared),candidate=candidate or '',
        passed=len(by[candidate]) if candidate else '',affected=ids(changed&fixed),recovered=ids(gains),
        recovered_count=len(gains) if candidate else '',posture_losses=len(loss) if candidate else '',
        lost=ids(lost),screen=meta.get('pass_screen','')))
    for w in sorted(fixed):
        cases.append(dict(source=folder.name,world=w,first=int(w in by[a]),repeat=int(w in by[b]),joint_miss=int(w in shared),
            candidate=int(w in by[candidate]) if candidate else '',affected=int(w in changed) if candidate else '',
            recovered=int(w in gains) if candidate else ''))
save('summary.csv',summary);save('cases.csv',cases)
print('Verified',count,'outcomes and',postures,'posture totals.',len(summary),'comparisons.',
    sum(bool(x['candidate']) and x['ceiling']>=2 for x in summary),'candidate comparisons with ceiling >=2.')
studies=[];timing=[]
assert set(config['case_studies'])=={r['source'] for r in summary if r['recovered']}
for tag in config['case_studies']:
    folder=Path('records/reports')/tag
    def load(filename):return list(csv.DictReader(text(folder/filename).splitlines()))
    controls=load('motion.csv');focus=load('focus.csv');events=load('handoff.csv')
    candidate=next(x['candidate'] for x in summary if x['source']==tag)
    for role in ['selected-first','selected-repeat',candidate]:
        for w in [167,297,439,465,677]:
            def keep(r):return r['world']==str(w) and r['role']==role
            item=next(x for x in focus if keep(x))
            track={int(r['k']):r for r in controls if keep(r)}
            if not track:
                assert tag=='rise-early-integral' and w in [167,465]
                studies.append(dict(source=tag,role=role,world=w,entry=item['entry'],eligible='',
                    stable=item['stable_controls'],roll=item['roll'],complete=item['complete'],
                    over_count='',start_across_401='',last='',speed401='',speed402='',speed403=''))
                continue
            entry=int(item['entry'])
            states=[track[k] for k in range(401,551)]
            stable=sum(int(r['stable']) for r in states)
            assert stable==int(item['stable_controls'])
            assert int(item['terminal'])==int(stable==150)
            info=next((r for r in events if keep(r)),{})
            if info:assert int(info['entry'])==entry
            rate=lambda k:float(track[k]['speed_rad_s'])
            active=[k for k in range(401,551) if rate(k)>1]
            start=401
            if rate(start)>1:
                while start>entry and rate(start-1)>1:start-=1
            else:start=''
            studies.append(dict(source=tag,role=role,world=w,entry=entry,
                eligible=info.get('eligible',''),stable=stable,roll=item['roll'],complete=item['complete'],
                over_count=len(active),start_across_401=start,last=active[-1] if active else '',
                speed401=rate(401),speed402=rate(402),speed403=rate(403)))
            if role==candidate and w in (439,677):
                for k in range(360,426):
                    timing.append(dict(source=tag,world=w,k=k,from_entry=k-entry,speed=rate(k),
                        tilt=float(track[k]['tilt_deg']),stable=int(track[k]['stable'])))
assert len(studies)==45 and len(timing)==396
save('transfers.csv',studies);save('timing.csv',timing)
