"""Portable recount of the split at state 646. No simulator needed."""
from pathlib import Path
import statistics,csv
OUT=Path(__file__).resolve().parents[2]/'records/reports/roll-landing-balance'
def rows(n):return list(csv.DictReader((OUT/n).open()))
def main():
    data=rows('worlds.csv');summary=rows('summary.csv');extra=rows('hip.csv')
    assert len(data)==len(extra)==5331 and len(summary)==12
    for line in summary:
        group=[z for z in data if all(z[k]==line[k] for k in ('role','branch','done'))]
        assert len(group)==int(line['n'])
        for key in ('angle646','effective646','missing_to641','missing642_646','pitch646','pitch649','pitch650','gain646','gain650','peak'):
            assert abs(float(line[key])-statistics.median(float(v[key]) for v in group))<2e-6
        for x in group:
            assert abs(float(x['peak'])-float(x['effective646'])-float(x['gain646']))<1e-5
        if line['done']=='0':
            print(line['role'],line['branch'],'would still be short',sum(float(x['vs_median'])<330 for x in group),'of',len(group))
    failed=[x for x in data if x['done']=='0' and x['branch']=='full']
    assert len(failed)==18 and sum(float(x['vs_median'])<330 for x in failed)==14
    assert len([x for x in failed if x['group']=='forward' and '643' in x['lost_steps']])==4
    for v in rows('feet.csv'):
        assert sum(int(v[k]) for k in ('left','right','both','none','other'))==int(v['n'])
    for row in rows('approach.csv'):
        sub=[x for x in extra if all(x[k]==row[k] for k in ('role','branch','off643'))]
        assert len(sub)==int(row['count'])
        assert abs(statistics.median(float(z['speed639']) for z in sub)-float(row['speed639']))<2e-6
        if row['branch']!='full':
            assert abs(statistics.median(float(z['target640']) for z in sub)-float(row['target640']))<2e-6
    print('PASS 5331 records, 18 complete-route angle misses, 14 below the median-based estimate')
if __name__=='__main__':main()
