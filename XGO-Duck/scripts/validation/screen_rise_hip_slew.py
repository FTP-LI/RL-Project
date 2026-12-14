"""Replay untouched outgoing targets up to the first single-joint change, without predicting later states."""
from pathlib import Path
import csv,sys
base=Path(__file__).resolve().parents[2]/'records/reports'
def read(f):
    with f.open(encoding='utf-8') as src:return list(csv.DictReader(src))
def limit(oldest,previous,current):
    # Start once all four increments come from standing. Leave the first positive step alone and retain the original 0.04 rad per-step limit.
    return min(current,max(.04,oldest+.12,previous-.04))
if __name__=='__main__':
    grouped={}
    for r in read(base/'rise-entry-wait/loads.csv'):
        if r['role']=='entry-wait' and r['entry'] and int(r['k'])>=int(r['entry']):
            grouped.setdefault('wait'+r['world'],[]).append((int(r['k']),float(r['hip_target'])))
    for r in read(base/'rise-rebound-sequence/aligned.csv'):
        if not r['tag'].startswith('wait'):
            grouped.setdefault(r['tag'],[]).append((int(r['k']),float(r['target'])))
    rows=[]
    for key,seq in grouped.items():
        assert all(k==seq[0][0]+i for i,(k,v) in enumerate(seq))
        indices=[i for i in range(28,min(49,len(seq))) if seq[i][1]-limit(seq[i-4][1],seq[i-1][1],seq[i][1])>2e-5]
        row=dict(tag=key,entry=seq[0][0],end=seq[-1][0],first='',original='',limited='')
        if indices:
            i=indices[0]
            row.update(first=seq[i][0],original=round(seq[i][1],6),limited=round(limit(seq[i-4][1],seq[i-1][1],seq[i][1]),6))
        print(*row.values())
        rows.append(row)
    path=base/'rise-hip-slew/screen.csv'
    if '--write' in sys.argv:
        with path.open('w',newline='') as dst:
            w=csv.DictWriter(dst,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    assert read(path)==[{k:str(v) for k,v in row.items()} for row in rows]
