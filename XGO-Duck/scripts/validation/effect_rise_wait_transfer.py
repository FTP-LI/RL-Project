"""Replay both minimum-wait decisions on each common input prefix up to the first switch."""
from pathlib import Path
import csv,io,sys,json
out=Path(__file__).resolve().parents[2]/'records/reports/rise-wait-transfer'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
def save(file,rows):
    buf=io.StringIO()
    wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    if '--write' in sys.argv:(out/file).write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert (out/file).read_text(encoding='utf8')==buf.getvalue()
meta=json.loads((out/'receipt.json').read_bytes())
gates=read('guards.csv')
comparison=[];detail=[]
for tag,snap in meta['snapshots'].items():
    first=snap['first'];original=snap['original']
    rows={r['arm']:r for r in read('summary.csv') if r['tag']==tag}
    for arm,r in rows.items():
        entry=int(r['entry'])
        pre=[v for v in gates if v['tag']==tag and v['arm']==arm and int(v['k'])<=entry]
        assert [int(v['k']) for v in pre]==list(range(first+1,entry+1))
        def switch(wait):
            return next((int(v['k']) for v in pre if not v['guards'] and int(v['k'])>=first+wait),None)
        base,trial=switch(original),switch(3)
        assert (base if arm.startswith('original') else trial)==entry
        separate=base!=trial
        detail.append(dict(tag=tag,arm=arm,wait=r['wait'],entry=entry,original_on_prefix=base,
               three_on_prefix=trial,decision_changes=int(separate),first_change=min(k for k in (base,trial) if k) if separate else '',
               at_three=next((v['guards'] or 'ready' for v in pre if int(v['k'])==first+3),'after_entry'),
               good=r['stable']))
    for rep in ('a','b'):
        a='original-'+rep;b='alternate-'+rep
        side=[next(v for v in detail if v['tag']==tag and v['arm']==name) for name in (a,b)]
        seq=next(v for v in read('sequence.csv') if v['tag']==tag and v['a']==a and v['b']==b)
        s,t=int(rows[a]['stable']),int(rows[b]['stable'])
        same_rule=not any(v['decision_changes'] for v in side)
        comparison.append(dict(tag=tag,rep=rep,original=original,entry_before=rows[a]['entry'],entry_after=rows[b]['entry'],
            changed_on_both=int(all(v['decision_changes'] for v in side)),unchanged_on_both=int(same_rule),
            target_step=seq['target_over_tol'],head_step=seq['head'],before=s,after=t,regression=int(s==150 and t<150),
            restored=int(s<150 and t==150 and all(v['decision_changes'] for v in side) and bool(seq['target_over_tol']))))
save('prefix.csv',detail);save('pairs.csv',comparison)
print('Verified',len(detail),'common prefixes and',len(comparison),'paired comparisons, original passes lost',
      sum(r['regression'] for r in comparison),'local paired gains',sum(r['restored'] for r in comparison))
