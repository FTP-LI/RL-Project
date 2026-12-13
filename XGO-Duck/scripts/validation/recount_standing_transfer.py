"""Run with plain Python on a clean checkout. No CUDA, simulator or training data required."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]/"records/reports/standing-transfer-repeatability"
def rows(name):
    with (ROOT/(name+".csv")).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))

def main():
    result=json.loads((ROOT/"comparison.json").read_bytes())
    roles=result["roles"]
    cases=rows("worlds");packets=rows("delivery");stats=rows("postures")
    traces=rows("trace");summary=rows("summary")
    assert len(cases)==896*3 and len(stats)==24
    winners=[];covered=True;rates=[]
    for j,role in enumerate(roles):
        group={int(r["world"]):r for r in cases if r["role"]==role}
        assert set(group)==set(range(896))
        wins={w for w,r in group.items() if int(r["timely"])*int(r["terminal"])*int(r["roll"])}
        winners.append(wins)
        assert len(wins)==result["complete"][j]
        assert all(int(r["complete"])==(w in wins) for w,r in group.items())
        left=sum(group[w]["command"]=="turn-left" for w in wins)
        assert left==result["left_turn_group"][j]
        print(role,"complete",len(wins),"left before roll",left)
        tab={}
        for r in stats:
            if r["role"]!=role:continue
            basis,pose=r["basis"],r["pose"]
            q=[v for v in group.values() if v[basis]==pose]
            assert len(q)==int(r["total"])
            for item in ("timely","terminal","roll","complete"):
                assert sum(int(v[item]) for v in q)==int(r[item])
            tab[basis,pose]=int(r["timely"])
            if j==2:covered &= int(r["timely"])*100>=95*len(q)
        assert len(tab)==8
        rates.append(tab)
        for w in (316,672,677):
            t=[r for r in traces if r["role"]==role and int(r["world"])==w]
            assert [int(r["step"]) for r in t]==list(range(330,551))
            for r in t:
                assert abs(sum(float(r[k])**2 for k in ("roll_rate","pitch_rate","yaw_rate"))**.5-float(r["speed"]))<1e-4
            passed=all(int(r["stable"]) for r in t[-150:])
            s,=[r for r in summary if r["role"]==role and int(r["world"])==w]
            delivery=[p for p in packets if int(p["world"])==w] if j==2 else []
            assert len(delivery)==int(s["packets"])==int(group[w]["packets"])
            for p in delivery:
                k=int(p["command"])
                assert abs(float(t[k+1-330]["previous_target_rad"])-float(p["actual_rad"]))<2e-5
                assert abs(float(t[k-330]["angle_rad"])-float(p["measured_rad"]))<2e-5
            assert passed==bool(int(group[w]["terminal"]))==bool(int(s["terminal"]))
            print("  case",w,"held packets",len(delivery),"last 150 steps stable",passed)
    a,b,t=winners
    assert len(packets)==result["packets"]
    assert all(float(p["proposed_rad"])-float(p["actual_rad"])>1e-5 for p in packets)
    exposed={int(p["world"]) for p in packets}
    assert sorted(exposed)==result["exposed"]
    assert sorted((t-(a|b))&exposed)==result["exposed_gains"]
    assert sorted(((a&b)-t)&exposed)==result["exposed_losses"]
    kept=all(n>=max(rates[0][k],rates[1][k]) for k,n in rates[2].items())
    assert covered==result["postures_95"] and kept==result["postures_retained"]
    print("exposed gains",result["exposed_gains"],"exposed losses",result["exposed_losses"])
    print("postures >=95%",covered,"all retained",kept)

if __name__=="__main__":main()
