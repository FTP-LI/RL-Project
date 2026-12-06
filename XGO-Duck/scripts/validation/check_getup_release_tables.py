"""Verify published get-up event timestamps using only Python's standard library."""
import csv
from pathlib import Path

OUT=Path(__file__).resolve().parents[2]/'records/reports/getup-223-428-load-response'


def first(rows, after, matches):
    count=0
    for r in rows:
        t=int(r['ms'])
        count=count+1 if t>=after and matches(r) else 0
        if count==10:return t-18
    raise ValueError('No sustained load event')


def main():
    with (OUT/'release-series.csv').open() as f:data=list(csv.DictReader(f))
    with (OUT/'support-events.csv').open() as f:events=list(csv.DictReader(f))
    assert len(events)==4 and len(data)==2400
    for e in events:
        rows=[r for r in data if (r['role'],r['world'])==(e['role'],e['world'])]
        assert [int(r['ms']) for r in rows]==list(range(2,1201,2))
        off=first(rows,300,lambda r:float(r['head_bw'])<=.05)
        back=first(rows,off+20,lambda r:float(r['head_bw'])>=.1)
        both=first(rows,300,lambda r:min(float(r[k]) for k in ('left_bw','right_bw'))>=.1)
        assert [off,both,back]==[int(e[k]) for k in ('head_unload_ms','both_loaded_ms','head_reloaded_ms')]
        print(e['world'],e['role'],off,both,back)


if __name__=='__main__':main()
