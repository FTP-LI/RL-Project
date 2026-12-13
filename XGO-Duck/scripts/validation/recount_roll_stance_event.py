"""Offline third-party recount. No simulator, hardware, or training environment needed."""
from recount_roll_boundary_77 import root,rows,read,sha,check
def main():
    assert __debug__
    p=root/"roll-angle-reserve";q=root/"roll-stance-event"
    base=[v for v in rows(p/'baseline.csv') if v['group']=='missed' and v["arm"].startswith('original')]
    assert len(base)==4
    counts={k:sum(int(v[k]) for v in base) for k in ('n','below330','within3','within6','feet650')}
    print('Original paired misses',counts)
    guard=read(p/"decision.json")
    assert not guard['passed'] and len(guard['guards'])==1
    assert sha(p/'guard.npz')==read(q/'files.json')['prior_guard']
    assert all(z["ready"]=="" for z in rows(p/'worlds.csv') if z["arm"]=="candidate-a")
    stop=guard['guards'][0]
    w=next(v for v in rows(p/'detail.csv') if v['arm']=="candidate-a" and int(v["world"])==stop['world'])
    assert w['changed']=='0' and stop["depth_mm"]>5
    print("protected stop",stop,"received offset",w["changed"])
    for report in (q,q/"selected-repeat"):
        if not (report/"decision.json").exists():continue
        result=read(report/"decision.json")
        if not result["guards"]:check(report.relative_to(root).as_posix())
        else:
            assert not result['passed']
            print(report.name,'protected',result['guards'])
        for arm in ("candidate-a","candidate-b"):
            a=[r for r in rows(report/"detail.csv") if r['arm']==arm]
            if not a:continue
            assert len(a)==892 and all((650<=int(v["onset"])<=659)==bool(int(v["changed"])) for v in a)
            selected=next(v for v in a if v["world"]=="196")
            t=next(v for v in rows(report/'worlds.csv') if v['arm']==arm and v['world']=='196')
            print(report.name,arm,'196 onset',selected["onset"],'ready',t["ready"] or 'unscored')
    meta=read(q/'clip.json')
    assert sha(q/"landing.mp4")==meta["sha256"] and [sha(x/'poses.npz') for x in (p,q)]==meta['poses']
    print("PASS: support, admissions, recorded stop and movie")
if __name__=='__main__':main()
