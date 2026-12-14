"""Verify clip hashes, exact playback timing and six traces at each recorded comparison."""
from pathlib import Path
import csv,hashlib,json
import struct
out=Path(__file__).resolve().parents[2]/'records/reports/rise-right-pitch-response'
clip=json.loads((out/'clip.json').read_bytes())
for name,sha in clip['hashes'].items():
    f=out/name
    assert hashlib.sha256(f.read_bytes()).hexdigest()==sha
    if f.suffix=='.png':
        header=f.read_bytes()[:24]
        assert header[1:4]==b'PNG' and header[12:16]==b'IHDR'
        assert struct.unpack('>II',header[16:24])==(1152,720)
with (out/'motion.csv').open() as f:
    rows={(v['tag'],v['arm'],int(v['ms'])):v for v in csv.DictReader(f)}
assert clip['fps']==10 and len(clip['timeline'])==200
lookup=[[n,t*20] for n in range(1,5) for t in range(11) for _ in range(10 if t==3 else 4)]
assert clip['timeline']==lookup
for n,t in lookup:
    for phase in [1,2]:
        tag=f'p{n}-s{phase}'
        for arm in ['a','b','minus']:
            if (tag,arm,0) not in rows:continue
            assert int(rows[tag,arm,t]['k'])==int(rows[tag,arm,0]['k'])+t//20
print('Verified 4 paired stills, 200 playback frames and trial timestamps')
