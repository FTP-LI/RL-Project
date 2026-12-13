"""Portable validation of switch timing and admission counts."""
from pathlib import Path
import csv,json,statistics
OUT=Path(__file__).resolve().parents[2]/'records/reports/roll-timer-transfer'
def read(file):return list(csv.DictReader((OUT/file).open()))
def main():
    obs=read('worlds.csv');jumps=read('jumps.csv');scores=json.loads((OUT/'decision.json').read_bytes())
    assert len(obs)==3584 and len(jumps)==3568
    ready={}
    for s in read('summary.csv'):
        name=s['arm']
        z=[r for r in obs if r['arm']==name]
        assert sorted(int(r['world']) for r in z)==list(range(896))
        for field in ('entered','done','landed','ready','eligible'):
            assert sum(int(r[field]) for r in z)==int(s[field])
        before={r['world'] for r in z if int(r['entered']) and float(r['peak685'])>=330}
        ready[name]={r['world'] for r in z if int(r['ready'])}
        assert before==ready[name] and len(before)==int(s['early'])
        for key in set(r['group'] for r in z):
            assert sum(int(r['ready']) for r in z if r['group']==key)==int(s[key])
        x=[r for r in jumps if r['arm']==name]
        assert len(x)==892
        print(name,len(before),'max step median',round(statistics.median(float(r['jump_rad']) for r in x),4),'head yaw',sum(r['joint']=='head_yaw' for r in x))
    for name in ['candidate','timer']:
        a,b=(ready[name+'-'+arm] for arm in 'ab')
        group=scores['scores'][name]
        assert (len(a)+len(b),len(a^b),len(a&b))==(group['total'],group['different'],group['both'])
    assert scores['scores']['timer']['minimum']==118 and not scores['passed']
    print('PASS 3584 records. No additional losses after the timing boundary. Timer not adopted.')
if __name__=='__main__':main()
