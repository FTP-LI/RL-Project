"""Summarize controller decisions on each arm's own state. No rerun or learning."""
import csv, io, json, sys
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-wait-floor'
def read(name):
    with (out/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(name,rows):
    b=io.StringIO()
    w=csv.DictWriter(b,list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    if '--write' in sys.argv:(out/name).write_text(b.getvalue(),encoding='utf8',newline='\n')
    assert (out/name).read_text(encoding='utf8')==b.getvalue()
def key(r):return r['role'],r['world']
clock={(*key(x),int(x['k'])):x for x in read('loads.csv')}
scores={key(x):x for x in read('focus.csv')}
rows=[]
for r in read('handoff.csv'):
    role,w=key(r)
    first=int(r['eligible'])
    entry=int(r['entry'] or 431)
    seq=[clock[role,w,i] for i in range(first-2,first+1)]
    at=seq[-1]
    assert all(abs(float(x['observed_tilt'])-float(r[k]))<.0002 for x,k in zip(seq,['prior2','prior1','observed_deg']))
    low=min(float(x['observed_tilt']) for x in seq)
    base=4 if float(r['minimum'])>=.4 else 1
    hold=int(r['delay'])
    skipped=role.startswith('floor-') and low<=15
    assert (hold==0)==(skipped or role.startswith('selected-'))
    assert hold==0 or hold==base
    # At first eligibility, the no-delay policy and support policy choose different
    # commands only when the received target differs from the recorded shadow target.
    if skipped:assert r['entry']==r['eligible'] and int(r['effective'])==0
    blocked=[clock[role,w,i] for i in range(first+hold,entry)]
    assert all(not int(x['ready']) for x in blocked)
    row=scores[role,w]
    rows.append(dict(role=role,world=w,fixed=row['fixed'],first=first,
        min_tilt_3=round(low,5),gyro_lag=int(at['gyro_lag']),gravity_lag=int(at['gravity_lag']),
        support_delay=base,delay=hold,tilt_skipped=int(skipped),blocked=len(blocked),
        head_blocked=sum(int(x['head_contact']) for x in blocked),entry=r['entry'],
        elapsed=entry-first if r['entry'] else '',actual_change=r['effective'],
        joint=r['joint'],command_shift=round(float(r['received'])-float(r['normal']),7),
        stable=row['stable_controls'],complete=row['complete']))
save('decisions.csv',rows)
for arm in ('support-a','floor-a','floor-b','support-b'):
    group=[r for r in rows if r['role']==arm]
    print(arm,'no extra wait',[x['world'] for x in group if x['tilt_skipped']],
          'received changes',[x['world'] for x in group if int(x['actual_change'])])
