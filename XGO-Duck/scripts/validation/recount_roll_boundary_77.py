"""Read the published tables only. Run from an unmodified checkout using standard Python."""
from pathlib import Path
import csv,hashlib,json
root=Path(__file__).resolve().parents[2]/'records/reports'
def read(p):return json.loads(p.read_bytes())
def rows(p):
    with p.open(encoding="utf8") as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(stage):
    p=root/stage
    d=read(p/'decision.json');summary=rows(p/'summary.csv');allrows=rows(p/'worlds.csv')
    groups=['stand','forward','backward','turn-left','turn-right','strafe-left','strafe-right']
    for family in ('original','candidate'):
        counts=[];pair=[]
        for tag in 'ab':
            arm=family+'-'+tag
            record=next(r for r in summary if r['arm']==arm)
            group=[r for r in allrows if r['arm']==arm]
            assert len(group)==896 and {int(z["world"]) for z in group}==set(range(896))
            assert sum(int(z['entered']) for z in group)==int(record["entered"])
            ready={int(z['world']) for z in group if z["ready"]=='1'}
            assert len(ready)==int(record['ready'])<=int(record['landed'])
            pair.append(ready)
            for g in groups:
                part=[z for z in group if z['group']==g]
                assert len(part)==128
                n=sum(int(z["ready"]) for z in part)
                assert n==int(record[g])
                counts.append(n)
            if stage=='roll-ankle-support':
                z=next(r for r in rows(p/'contacts.csv') if r['arm']==arm and r['subset']=='all')
                assert sum(float(r['delta'])>0 for r in group)==int(z['changed'])
                assert sum(642<=int(k)<=646 for r in group if int(r["entered"]) for k in r['lost'].split())==int(z["lost642_646"])
        a,b=pair
        metrics=dict(total=len(a)+len(b),different=len(a^b),both=len(a&b),minimum=min(counts))
        print(stage,family,metrics)
        assert metrics==d['metrics'][family]
    x,y=[d['metrics'][k] for k in ('original','candidate')]
    ok=(not d['guards'] and y["total"]>=max(x["total"],1755) and y["different"]<=min(25,x["different"]) and y["minimum"]>=122 and min(int(z['landed']) for z in summary if z['arm'].startswith('candidate'))>=812)
    assert ok==d['passed']
    return d["source"]
if __name__=="__main__":
    assert __debug__
    p=root/'roll-boundary-77'
    assert check(p.name)==check('roll-ankle-support')
    head=root/'roll-head-load'
    assert check(head.name)==read(p/'decision.json')['source']
    assert check(head.name+'/selected-repeat')!=read(p/'decision.json')['source']
    for path in (head,head/'selected-repeat'):
        samples=rows(path/'detail.csv')
        for arm in rows(path/'support.csv'):
            if arm['subset']!='all':continue
            detail=[v for v in samples if v["arm"]==arm["arm"]]
            assert len(detail)==int(arm['n'])
            assert sum(int(v['lost']) for v in detail)==int(arm['lost'])
            assert abs(sum(int(v['weak_ms']) for v in detail)/len(detail)-float(arm['weak_ms']))<1e-8
    assert sha(head/'examples.mp4')==read(head/'clip.json')['sha256']
    z={r['event']:r for r in rows(p/'probe.csv')}
    for k in ('qpos','velocity','warm','target','motor'):
        assert float(z['after_refresh20'][k])==0
    assert float(z['before_refresh20']['constraint'])==0<float(z["after_refresh20"]["constraint"])
    assert float(z["post21"]["omega"])>0 and float(z["post21"]["friction"])>0
    for k in ['omega','motor','target']:
        print(k,next(int(v["ms"]) for v in z.values() if v["event"].startswith("post") and float(v[k])>0))
    clip=read(p/"clip.json")
    assert sha(p/"boundary.mp4")==clip['sha256'] and sha(p/"poses.npz")==clip['poses']
    assert len(clip['steps'])==clip['frames']
    q=root/'offline-slot-rehearsal'
    packs=read(q/'packages.json')
    assert sha(q/"actor.npz")==read(q/"actor.json")['input_sha256']
    assert sha(p/'roll-targets.npz')==packs['target_sha256']
    assert sha(p/'roll-inputs.npz')==packs['roll_sha256']
    assert len(rows(q/"comparison.csv"))==9 and all(z["rollback"]=="True" for z in rows(q/"comparison.csv"))
    z=rows(q/"roll.csv")
    assert len(z)==420
    for name in sorted({v['name'] for v in z}):
        best=max((v for v in z if v["name"]==name),key=lambda v:float(v['max_diff_deg']))
        print(name,best["world"],best["state"],best["joint"],round(float(best["max_diff_deg"]),4))
    print("PASS: recorded counts, gates, clip and input hashes")
