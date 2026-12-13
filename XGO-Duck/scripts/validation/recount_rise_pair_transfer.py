"""Reconstruct the transfer events using only the published rows."""
import csv,statistics
from pathlib import Path
from collections import defaultdict
BASE=Path(__file__).resolve().parents[2]/'records/reports/rise-pair-transfer'
def rows(name):
    with (BASE/(name+'.csv')).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def main():
    signals=defaultdict(list)
    for s in rows("signals"):signals[s['source'],s['role'],s['world']].append(s)
    events=rows('events')
    assert len(signals)==len(events)==47 and sum(map(len,signals.values()))==6412
    ok=defaultdict(list)
    for event in events:
        seq=signals[event['source'],event['role'],event['world']]
        if not event['entry']:
            assert len(seq)==141 and not any(x['relative'] for x in seq)
            continue
        for x,offset in zip(seq,range(-35,101),strict=True):
            assert int(x['relative'])==int(x['k'])-int(event['entry'])==offset
        for name,test in [('yaw1',lambda x:abs(float(x['yaw']))>1),('right_off',lambda x:x['right']=='0'),('left_off',lambda x:x['left']=='0'),('tilt20',lambda x:float(x['tilt'])>20)]:
            assert next((x['relative'] for x in seq[35:] if test(x)),'')==event[name]
        ok[event['rise']].append((event,seq))
    for outcome,total,off in [('1',21,1),('0',22,21)]:
        assert len(ok[outcome])==total
        assert sum(e['right_off']!='' for e,t in ok[outcome])==off
        print('rise',outcome,'right off',off,'/',total,'yaw > 1 in absolute value',sum(e['yaw1']!='' for e,t in ok[outcome]))
        for k in (20,25,30,35):
            print(k,round(statistics.median(float(t[35+k]['left_hip_yaw']) for e,t in ok[outcome]),4))
        for e,t in ok[outcome]:
            if e['world']=='672':print('672',e['source'],e['role'],t[65]['left_hip_yaw'],t[65]['yaw'])
    print('PASS | 6412 observations | 43 real controller entries')
if __name__=='__main__':main()
