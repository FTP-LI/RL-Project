"""Reproduce the sustained pairwise separations with the standard library."""
from pathlib import Path
import csv
p=Path(__file__).resolve().parents[2]/'records/reports/rise-tracking-pair'
def data(f):
    with (p/f).open(encoding='utf8') as a:return list(csv.DictReader(a))
def onset(records,key,cut,period=3):
    rows={};names=set()
    for r in records:
        j=int(r['dt']);w=int(r['world']);role=r['role']
        if not 0<=j<36 or w==672:continue
        name=r.get("joint",key);names.add(name)
        bad=w==439 or (w==531 and role=='selected-first')
        rows.setdefault((name,j,bad),[]).append(float(r[key]))
    found=[]
    for name in sorted(names):
        count=0
        for j in range(36):
            a,b=rows[name,j,True],rows[name,j,False]
            assert len(a)==3 and len(b)==5
            sign=1 if min(a)-max(b)>cut else -1 if min(b)-max(a)>cut else 0
            count=count+sign if count*sign>=0 and sign else sign
            if abs(count)==period:
                found.append((j+1-period,name,sign));break
    return sorted(found)
def main():
    j=data("joints.csv");a=data("body.csv")
    assert len(a)==710 and len(j)==9940 and len(data('release.csv'))==28
    for f,cut in [('target',.02),('measured',.02),('error',.02),('speed',.3)]:
        print(f,onset(j,f,cut))
    print("head tilt",onset(a,'head_tilt',2))
    assert all(abs(float(x['target'])-float(x['measured'])-float(x['error']))<2e-6 for x in j)
    for item in data('events.csv'):
        t=[x for x in a if x['world']==item['world'] and x['role']==item['role'] and int(x['dt'])>=0]
        for field,test in [('over20',lambda x:float(x['tilt'])>20),('left_off',lambda x:x['left']=='0'),('right_off',lambda x:x['right']=='0'),('head_on',lambda x:x['head']=='1')]:
            assert next((x['dt'] for x in t if test(x)),'')==item[field]
    print('PASS | 710 samples | 9940 joint rows | 28 handoffs')
if __name__=='__main__':main()
