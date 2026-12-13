"""Recount the two snapshot pairs and check the retained protected stop, using standard Python."""
from recount_roll_boundary_77 import root, rows, read, sha, check

def main():
    assert __debug__
    large=root/"roll-hip-amplitude"
    report=root/"roll-stance-amplitude"
    stop=read(large/"decision.json")
    assert not stop["passed"] and len(stop["guards"])==1
    event=stop["guards"][0]
    assert event["world"]==628 and event["depth_mm"]>5
    assert all(not r["ready"] for r in rows(large/"worlds.csv") if r["arm"]=="candidate-b")
    print("Protected stop",event)
    sources=[]
    for path in (report,report/"selected-repeat"):
        if not path.exists():continue
        result=read(path/"decision.json")
        if result["guards"]:
            assert not result["passed"]
            print("Protected stop",result["guards"])
        else:
            sources.append(check(path.relative_to(root).as_posix()))
        for arm in ("candidate-a","candidate-b"):
            detail=[x for x in rows(path/"detail.csv") if x["arm"]==arm]
            if not detail:continue
            assert len(detail)==892
            data=[x for x in rows(path/"by-onset.csv") if x["stage"]==report.name and x["arm"]==arm]
            assert len(data)==2
            for row in data:
                early=row["group"]=="early"
                assert float(row["rad"])==(.30 if early else .15)
                assert int(row["n"])==sum(int(x["onset"])==650 if early else 651<=int(x["onset"])<=659 for x in detail)
            assert sum(int(x["changed"]) for x in detail)==sum(int(x["n"]) for x in data)
            for w in ("196","628"):
                x=next(z for z in detail if z["world"]==w)
                y=next(z for z in rows(path/"worlds.csv") if z["world"]==w and z["arm"]==arm)
                print(path.name,arm,w,"onset",x["onset"],"ready",y["ready"] or "unscored")
    assert len(set(sources))==len(sources)
    clip=read(report/"clip.json")
    assert sha(report/"landing.mp4")==clip["sha256"] and sha(report/"comparison.npz")==clip["poses"]
    assert len(clip["steps"])==clip["frames"]
    print("PASS: protected stop, paired counts, onset groups and movie")

if __name__=="__main__":main()
