"""Reconstruct a causal five-reading feature at the first admissible handoff."""
import csv,hashlib,json,sys,io
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-readiness-signal'
config=json.loads((root/'configs/experiments/rise_readiness_signal.json').read_bytes())
def data(name):
    p=next(k for k in config['source'] if k.endswith('/'+name))
    source=(root/p).read_text(encoding='utf8')
    assert hashlib.sha256(source.encode()).hexdigest()==config['source'][p]
    return list(csv.DictReader(source.splitlines()))
def save(file,rows):
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=rows[0],lineterminator='\n')
    w.writeheader();w.writerows(rows)
    if '--write' in sys.argv:(out/file).write_text(buf.getvalue(),encoding='utf8',newline='')
    assert (out/file).read_text(encoding='utf8')==buf.getvalue()
loads=data('loads.csv');motion=data('motion.csv');focus=data('focus.csv')
events=data('handoff.csv');checks=data('entry_check.csv')
gate=config['gate'];assert gate['tilt_deg']==15 and config['live_tilt']==19 and config['steps']==5
rows=[];samples=[];peaks=[]
for item in checks:
    role=item['role'];world=item['world']
    def match(r):return (r['role'],r['world'])==(role,world)
    t={int(x['k']):x for x in loads if match(x)}
    assert len(t)==int(item['n'])
    for x in t.values():
        ready=not int(x['head_contact']) and min(float(x['left_bw']),float(x['right_bw']))>=gate['min_foot_bw'] and float(x['height_m'])>=gate['min_height_m'] and float(x['observed_tilt'])<=19 and float(x['observed_speed'])<=gate['speed_rad_s']
        assert ready==bool(int(x['ready']))
    if not item['first']:
        assert not item['entry'];continue
    first=int(item['first'])
    event=next(r for r in events if match(r))
    assert int(event['eligible'])==first and int(t[first]['ready'])
    seq=[t[k] for k in range(first-4,first+1)]
    for z in seq:samples.append({key:z[key] for key in ('role','world','k','eligible','head_contact','observed_tilt','observed_speed','left_bw','right_bw')})
    minimum=min(float(z[s+'_bw']) for z in seq for s in ('left','right'))
    old=next(r for r in focus if match(r))
    peak=[r for r in motion if match(r) and 380<=int(r['k'])<=425]
    if peak:
        high=max(peak,key=lambda r:float(r['speed_rad_s']))
        at=int(high['k']);assert len(peak)==46
    rows.append(dict(role=role,world=world,first=first,entry=item['entry'],tilt=t[first]['observed_tilt'],
        speed=t[first]['observed_speed'],left=t[first]['left_bw'],right=t[first]['right_bw'],
        five_minimum=minimum,proposed_delay=4 if minimum>=.40 else 1,
        peak=at if peak else '',distance=401-at if peak else '',historical_stable=old['stable_controls']))
for item in data('transfers.csv'):
    if item['world'] not in ('439','677') or item['role'].startswith('selected'):continue
    segment=[r for r in data('timing.csv') if r['source']==item['source'] and r['world']==item['world'] and int(r['k'])>=380]
    peak=max(segment,key=lambda r:float(r['speed']))
    assert len(segment)==46 and int(peak['from_entry'])==int(peak['k'])-int(item['entry'])
    peaks.append(dict(source=item['source'],world=item['world'],entry=item['entry'],peak=peak['k'],
        speed=peak['speed'],distance=401-int(peak['k']),stable=item['stable']))
assert len(rows)==24 and len(peaks)==6
save('signals.csv',rows);save('before.csv',samples);save('peaks.csv',peaks)
print('Checked',len(loads),'input rows,',len(rows),'eligible transfers,',len(samples),'causal samples and',len(peaks),'peak times')
