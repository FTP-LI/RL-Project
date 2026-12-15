"""Reconcile fixed rise cases with four local trials. No simulation or training."""
import csv, io, json, hashlib, sys
from pathlib import Path
import numpy as np

base=Path(__file__).resolve().parents[2]
dest=base/'records/reports/rise-roster-audit'
def read(file):
    return json.loads(file.read_bytes())
def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def save(name,table):
    buf=io.StringIO()
    out=csv.DictWriter(buf,list(table[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(table)
    if '--write' in sys.argv:
        (dest/name).write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert (dest/name).read_text(encoding='utf8')==buf.getvalue(),name

cfg=read(base/'configs/experiments/rise_roster_audit.json')
official=cfg['official']
assert len(set(official))==len(official)==8
assert official==read(base/cfg['sources'][0])['fixed']
history=rows(base/cfg['sources'][1])
arms={r['role'] for r in history}
assert len(arms)>=3
for arm in arms:
    trial=[r for r in history if r['role']==arm]
    assert len(trial)==len({int(r['world']) for r in trial})==896
    assert sorted(int(r['world']) for r in trial if int(r['fixed']))==official

coverage=[]
overview=[]
membership=[]
for name in cfg['stages']:
    here=dest.parent/name
    meta=read(here/'receipt.json')
    worlds=meta['worlds']
    roles=meta['order']
    assert len(worlds)==len(set(worlds))==10 and meta['other_playback']==886
    assert set(cfg['tracked'])<=set(worlds)
    assert hashlib.sha256((here/'states.npz').read_bytes()).hexdigest()==meta['packet_hash']
    with np.load(here/'states.npz') as packet:
        used=packet['used']
        feet=packet['feet']
    scores={(r['role'],int(r['world'])):r for r in rows(here/'summary.csv')}
    assert len(scores)==len(roles)*len(worlds)
    for j,role in enumerate(roles):
        for i,w in enumerate(worlds):
            row=scores[role,w]
            hits=np.flatnonzero(used[j,:,i])+349
            assert int(row['applied'])==len(hits)
            assert row['first']==(str(hits[0]) if len(hits) else '')
            assert int(row['left'])==int((~feet[j,-150:,i,0].astype(bool)).sum())
    for w in sorted(set(official)|set(worlds)):
        membership.append(dict(stage=name,world=w,official=int(w in official),
                               tracked=int(w in cfg['tracked']),closed_loop=int(w in worlds)))
    groups={}
    for role in roles:
        if not role.startswith('original'):
            groups.setdefault(role.removesuffix('-a').removesuffix('-b'),[]).append(role)
    for group,labels in groups.items():
        assert 1<=len(labels)<=2
        tested=acted=consistent=0
        for w in official:
            record=dict(stage=name,group=group,world=w,closed_loop=int(w in worlds),
                        original_a='',original_b='',applied_a='',applied_b='',stable_a='',stable_b='',
                        local_gain_a='',local_gain_b='',repeated_local_gain='',formal_eligible=0)
            if w in worlds:
                tested+=1
                orig=[scores['original-'+s,w] for s in 'ab']
                for s,r in zip('ab',orig):
                    record['original_'+s]=int(r['stable'])
                hits=[]
                for s,role in zip('ab',labels):
                    candidate=scores[role,w]
                    record['applied_'+s]=int(candidate['applied'])
                    record['stable_'+s]=int(candidate['stable'])
                    # A local improvement requires a correction before both originals failed.
                    improved=bool(candidate['first'] and int(candidate['stable'])==150 and
                                  all(r['first_miss'] and int(candidate['first'])<int(r['first_miss']) for r in orig))
                    record['local_gain_'+s]=int(improved)
                    hits.append(improved)
                acted+=int(any(int(scores[role,w]['applied']) for role in labels))
                if len(hits)==2:
                    record['repeated_local_gain']=int(all(hits))
                    consistent+=int(all(hits))
            coverage.append(record)
        overview.append(dict(stage=name,group=group,repeats=len(labels),tested=tested,
                             unobserved=len(official)-tested,acted=acted,
                             repeated_local_gain=consistent if len(labels)==2 else '',formal_eligible=0))
save('membership.csv',membership)
save('coverage.csv',coverage)
save('overview.csv',overview)
print('Verified',len(arms),'full reference arms,',len(overview),'local comparisons,',len(coverage),'fixed-case rows. Local scoring only.')
