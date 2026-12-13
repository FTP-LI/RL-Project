"""Recount the recorded first command and the fixed-angle gain projection without a simulator."""
from pathlib import Path
import csv
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-feedback-start'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
check=read('check.csv')
first=read('first.csv')
onset=read('onset.csv')
timeline=read('timeline.csv')
assert len(timeline)==636 and len(check)==13 and len(onset)==130
assert max(float(r['max_reconstruction_error']) for r in timeline)<3e-8
for w in ('297','677','223','439'):
    a,b='selected-first','selected-repeat'
    f={r['signal']:r['first'] for r in first if r['world']==w}
    match=lambda rows,role:[r for r in rows if r['world']==w and r['role']==role]
    left,right=[match(onset,x) for x in (a,b)]
    if w in ('297','677'):
        assert left[0]['k']==right[0]['k']==f['target']
        for u,v in zip(left,right):
            assert u['joint']==v['joint'] and u['plan']==v['plan']
            assert abs(float(u['increment'])-.1*(float(u['plan'])-float(u['actual'])))<1e-7
        u,v=max(zip(left,right),key=lambda x:abs(float(x[0]['sent'])-float(x[1]['sent'])))
        print(w,'first physical',f['qpos'],'contact',f['contact'],'command',f['target'],u['joint'],
              'delta',round(float(u['sent'])-float(v['sent']),8))
    for arm in (a,b):
        seq=[r for r in match(timeline,arm) if 335<=int(r['clock'])<375]
        hit=next(r for r in seq if float(r['max_integral'])>.119999)
        print(w,arm,'first cap',hit['k'])
print('Matched',len(timeline),'control packets')
