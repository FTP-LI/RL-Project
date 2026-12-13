"""Independent CSV-only check of all seven groups, speed screens, and the intervention in 325."""
from recount_roll_boundary_77 import root,rows,read,sha
from itertools import groupby

d=root/"turn-left-instant"
def main():
    assert __debug__
    scores=rows(d/"scores.csv");errors=rows(d/"errors.csv");signals=rows(d/"signals.csv")
    prior=read(root/"turn-left-325/cap-decision.json")
    result=read(d/"cap-decision.json")
    groups=('stand','forward','backward','turn-left','turn-right','strafe-left','strafe-right')
    for arm in ("original-a","original-b","forward-0135","lateral-028","combined","turn-cap","instant-cap"):
        data=[v for v in signals if v["arm"]==arm]
        assert [int(v["k"]) for v in data]==list(range(1125,2125))
        count=0;first=None
        for v in data:
            val=float(v["request"]);k=int(v["k"])
            count=count+1 if k>=1175 and val>.8 else 0
            want=.8 if (arm=="instant-cap" and count>0) or (arm=="turn-cap" and count>=25) else val
            assert abs(float(v["actual"])-want)<1e-6
            if val!=want and first is None:first=k
        longest=max((len(list(g)) for flag,g in groupby(float(v["request"])>.8 for v in data[50:]) if flag),default=0)
        print(arm,'first change',first,'max high run',longest,'both feet',sum(v["left"]==v["right"]=="1" for v in data))
        if arm=="turn-cap":assert first is None and not prior["passed"]
        if arm=="instant-cap":assert (first is not None)==(325 in result["results"]["selected-first"]["affected"])
    for role,rec in result["results"].items():
        by={s["arm"]:s for s in scores if s["role"]==role}
        curr=by["instant-cap"]
        assert sum(int(curr[k]) for k in groups)==rec["complete"]==int(curr["complete"])
        err={(s["arm"],s["command"]):s for s in errors if s["role"]==role}
        ok=curr["functional"]=="1" and rec["complete"]>=852
        for key in groups:
            assert int(curr[key])==rec["groups"][key]
            ok &= int(curr[key])>=max([122]+[int(by[arm][key]) for arm in ("original-a","original-b")])
        for name in ("forward","strafe-left","strafe-right"):
            for k in ("full_mae","steady_mae"):
                ok &= float(err["instant-cap",name][k])<min(float(err[a,name][k]) for a in ("original-a","original-b"))
        if role=="selected-first":
            ok &= 325 in rec["affected"] and curr["success"]=="1" and float(curr["yaw_speed"])>=.28 and float(curr["yaw_error"])<=.20
        assert ok==rec["passed"]
        print(role,rec["complete"],"passed",ok)
    assert result["passed"]==(len(result["results"])==2 and all(v["passed"] for v in result["results"].values()))
    clip=read(d/'clip.json')
    assert sha(d/"turn.mp4")==clip["sha256"] and sha(d/"comparison.npz")==clip["source"]
    print("PASS: control receipt, seven groups, matched speed and clip")
if __name__=="__main__":main()
