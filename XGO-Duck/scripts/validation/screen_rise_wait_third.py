"""Check earlier eligible steps only through the last common pre-command reading."""
import csv,io,sys
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-wait-third'
def read(name):
    with (out.parent/'rise-wait-floor'/name).open() as fp:return list(csv.DictReader(fp))
src=read('decisions.csv')
states={(r['role'],r['world'],int(r['k'])):r for r in read('loads.csv')}
rows=[]
for r in src:
    role,w=r['role'],r['world']
    if not r['entry']:continue
    first,entry,wait=map(int,[r['first'],r['entry'],r['delay']])
    hist=[states[role,w,k] for k in range(first-2,first+1)]
    outside=all(float(v['observed_tilt'])>15 for v in hist)
    assert abs(min(float(v['observed_tilt']) for v in hist)-float(r['min_tilt_3']))<.00001
    if role.startswith('floor'):assert bool(wait)==outside
    ready=[k for k in range(first,entry+1) if int(states[role,w,k]['ready'])]
    assert first in ready and min(k for k in ready if k>=first+wait)==entry
    delay=3 if outside else 0
    proposed=next((k for k in ready if k>=first+delay),None)
    kind='defer' if proposed is None else ('earlier' if proposed<entry else 'same')
    rows.append(dict(role=role,world=w,first=first,wait=wait,trial=delay,entry=entry,
                     trial_entry=proposed,change=kind,first_decision=proposed or entry if kind!='same' else '',
                     old_stable=r['stable'],old_pass=r['complete']))
buf=io.StringIO()
wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
if '--write' in sys.argv:(out/'screen.csv').write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert (out/'screen.csv').read_text(encoding='utf8')==buf.getvalue()
print('Verified',len(rows),'historical handoffs through the last common pre-action reading')
