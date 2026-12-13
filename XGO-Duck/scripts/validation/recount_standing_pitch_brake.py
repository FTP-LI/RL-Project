"""Run with plain Python on a clean checkout. No CUDA, simulator or training data required."""
import csv,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]/"records/reports/standing-pitch-brake"
def rows(name):
    with (ROOT/(name+".csv")).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))

def main():
    result=json.loads((ROOT/"comparison.json").read_bytes())
    roles=result["roles"]
    cases=rows("worlds");packets=rows("delivery");stats=rows("postures")
    traces=rows("trace");summary=rows("summary")
    assert len(cases)==896*3 and len(stats)==24
    winners=[];covered=True;rates=[]
    assert __debug__ and len(packets)==result["eligible_packets"]
    for p in packets:
        value=lambda k:float(p[k])
        assert 24<=value("command")-value("entry")<40 and value("rate")>.30 and value("pitch_sin")>0
        assert min(value("left_bw"),value("right_bw"))>=.10 and int(p["head"])==0
        delta=min(.04,.02*value("rate"))
        for original,prior,actual,offset,bounds in [('proposed_rad','prior_rad','actual_rad',delta,[-1.5707963267949019, 1.5707963267948912]),('right_proposed','right_prior','right_actual',-delta,[-1.5707963267949054, 1.5707963267948877])]:
            dest=max(bounds[0],min(bounds[1],value(original)+offset))
            assert abs(value(actual)-max(value(prior)-.04,min(value(prior)+.04,dest)))<2e-5
        assert int(p["applied"])==int(max(abs(value("actual_rad")-value("proposed_rad")),abs(value("right_actual")-value("right_proposed")))>1e-5)
    clip=json.loads((ROOT/"clip.json").read_bytes())
    assert clip["frames"]==len(clip["steps"])==112 and clip["fps"]==12
    assert hashlib.sha256((ROOT/"handoff.mp4").read_bytes()).hexdigest()==clip["sha256"]
    assert len(packets)==7
    assert all(abs(float(p["right_actual"])-float(p["right_proposed"]))<2e-5 and
               abs(float(p["right_actual"])-float(p["right_prior"])+.04)<2e-5 and
               float(p["actual_rad"])-float(p["proposed_rad"])>1e-5 for p in packets)
    packets=[p for p in packets if int(p['applied'])]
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
        for w in (439,672,677,531):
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
            part=t[40:121]
            assert int(part[0]["step"])==370 and int(part[-1]["step"])==450
            gap=next((i for i in range(79) if sum(int(r["feet"]) for r in part[i:i+3])==0),81)
            count=longest=0
            for row in part[:gap]:
                count=count+1 if float(row["yaw_rate"])<-1 else 0
                longest=max(longest,count)
            assert longest*20==int(s["negative_yaw_ms"])
            print("  case",w,"changed packets",len(delivery),"last 150 steps stable",passed)
    a,b,t=winners
    assert len(packets)==result["packets"]
    exposed={int(p["world"]) for p in packets}
    assert sorted(exposed)==result["exposed"]
    assert sorted((t-(a|b))&exposed)==result["exposed_gains"]
    assert sorted(((a&b)-t)&exposed)==result["exposed_losses"]
    kept=all(n>=max(rates[0][k],rates[1][k]) for k,n in rates[2].items())
    assert covered==result["postures_95"] and kept==result["postures_retained"]
    fixed={152,176,223,297,404,428,439,677}
    assert [sorted(v&fixed) for v in winners]==result["fixed"]
    assert sorted((t-(a|b))&fixed&exposed)==result["fixed_exposed_gains"]
    qualified=covered and kept and len(result["fixed_exposed_gains"])>=2
    print("postures >=95%",covered,"all retained",kept,"fixed gains",result["fixed_exposed_gains"])
    print("PASS recount. Eligible for further qualification:",qualified)

if __name__=="__main__":main()
