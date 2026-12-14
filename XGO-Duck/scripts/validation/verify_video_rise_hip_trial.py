"""Verify clip hashes, exact playback timing and three traces at each recorded comparison."""
from pathlib import Path
import csv,hashlib,json
import struct
out=Path(__file__).resolve().parents[2]/'records/reports/rise-hip-trial'
clip=json.loads((out/'clip.json').read_bytes())
for name,sha in clip['hashes'].items():
    f=out/name
    assert hashlib.sha256(f.read_bytes()).hexdigest()==sha
    if f.suffix=='.png':
        header=f.read_bytes()[:24]
        assert header[1:4]==b'PNG' and header[12:16]==b'IHDR'
        assert struct.unpack('>II',header[16:24])==(1024,720)

with (out/'motion.csv').open() as f:
    rows={(v['scene'],int(v['k'])):v for v in csv.DictReader(f)}
assert clip['fps']==10
with (out/'summary.csv').open() as f:cross={x['scene']:x['crossed'] for x in csv.DictReader(f)}
lookup=[]
for n in range(1,5):
    for k in range(362,421):
        rr=[rows[f'p{n}-'+arm,k] for arm in ('a','b','cap')]
        held=any(v['trigger']=='1' or cross[v['scene']]==str(k) for v in rr)
        lookup.extend([[n,k]]*(6 if held or k in (362,365,369,401,420) else (2 if k<=373 or 401<=k<=410 else 1)))
assert clip['timeline']==lookup and len(rows)==708
print('Verified 4 synchronized stills and',len(lookup),'timestamps')
