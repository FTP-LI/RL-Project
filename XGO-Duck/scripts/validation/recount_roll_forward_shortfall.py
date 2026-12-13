"""Recompute contact-weighted progress and gate counts with the standard library."""
from pathlib import Path
import csv,hashlib,json,math
D=Path(__file__).resolve().parents[2]/'records/reports/roll-forward-shortfall'
def rows(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def main():
    assert __debug__
    cases=rows('summary');steps=rows('steps');allruns=rows('worlds')
    info=json.loads((D/'clip.json').read_bytes())
    assert len(info['steps'])==info['frames'] and sorted(set(info['steps']))==list(range(600,661))
    for name,tag in [('matched.mp4','sha256'),('cases.npz','poses')]:
        assert hashlib.sha256((D/name).read_bytes()).hexdigest()==info[tag]
    assert len(cases)==10 and len(steps)==1010 and len(allruns)==1777
    for row in cases:
        selected=[z for z in steps if (z['role'],z['world'])==(row['role'],row['world'])]
        assert [int(z['k']) for z in selected]==list(range(600,701))
        angle=0;lost=0;history=[]
        for z in selected:
            d=float(z['delta'])
            angle+=d
            assert abs(float(z['lateral']))<1e-7
            loss=max(0,d)*(1-int(z['ground']))
            lost+=loss
            for got,expected in [(angle,'angle'),(loss,'ungrounded'),(angle-lost,'effective')]:
                assert math.isclose(got,float(z[expected]),abs_tol=1e-6)
            history.append(angle-lost)
        peak=max(history)
        assert history.index(peak)+600==int(row['peak_k'])
        assert math.isclose(peak,float(row['peak_effective']),abs_tol=1e-6)
        assert (peak>=330)==(row['result']=='admitted')
        if row['result']=='angle':print(row['world'],row['role'],row['peak_k'],round(peak,4),round(330-peak,4))
    for cohort in ['forward','all']:
        for result in ['angle','admitted']:
            subset=[r for r in allruns if (r['command']==cohort or cohort=='all') and r['result']==result]
            total=sum(int(x['air625']) for x in subset)
            groups=[r for r in rows('cohorts') if r['cohort']==cohort and r['result']==result and int(r['k'])==625]
            assert sum(int(x['scenes']) for x in groups)==len(subset)
            assert sum(int(x['airborne']) for x in groups)==total
            print(cohort,result,'no ground at 625',total,'/',len(subset))
    print('PASS 10 traces, 1777 roll starts and clip hashes')
if __name__=='__main__':main()
