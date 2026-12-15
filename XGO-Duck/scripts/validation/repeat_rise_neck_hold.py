"""Check unchanged controls across two separate experiments, without pooling scores."""
from pathlib import Path
import json,csv,hashlib,io,sys
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-neck-hold'
folders=[out.parent/'rise-neck-tick',out]
def open_csv(f):
    with f.open(encoding='utf8') as fd:return list(csv.DictReader(fd))
def trace(folder,tag):
    receipt=json.loads((folder/'receipt.json').read_bytes())
    f=folder/(tag+'.npz')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==receipt['traces'][tag]
    with np.load(f) as z:return dict(z),receipt['snapshots'][tag]
rows=[]
for tag in ['297-low','297-high','439','677']:
    (a,src),(b,dst)=[trace(f,tag) for f in folders]
    assert src==dst
    for j,arm in [(0,'original-a'),(3,'original-b')]:
        x,y=[next(r for r in open_csv(f/'summary.csv') if r['tag']==tag and r['arm']==arm) for f in folders]
        for field in ['q','v','obs','prev','feet','head','received','target']:
            np.testing.assert_array_equal(a['initial_'+field][j],b['initial_'+field][j])
        second=float(abs(a['received'][j,1]-b['received'][j,1]).max())
        if tag.startswith('297'):assert second==0
        def first(mask):
            ix=np.flatnonzero(mask)
            return int(ix[0])+src['clock'] if len(ix) else None
        u=a['received'][j]-b['received'][j]
        v=a['v'][j,:,3:6]-b['v'][j,:,3:6]
        rows.append(dict(tag=tag,arm=arm,second_max_rad=second,first=src['clock'],head=first(a['head'][j]!=b['head'][j]),
            body=first(np.max(abs(v),axis=1)>.05),command=first(np.max(abs(u),axis=1)>2e-5),
            tick_entry=x['entry'],hold_entry=y['entry'],tick_good=x['stable'],hold_good=y['stable']))
buf=io.StringIO();w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
w.writeheader();w.writerows(rows)
f=out/'repeat.csv'
if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert f.read_text(encoding='utf8')==buf.getvalue()
print('Verified eight original-control comparisons and first two packets, with raw second-packet differences')
