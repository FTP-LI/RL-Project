"""Recount the published preflight and inference evidence without loading the simulator."""
import csv,json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/route-drive-preflight'
cfg=json.loads((root/'configs/experiments/route_drive_preflight.json').read_bytes())
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
rows=read('summary.csv')
scores=read('inference.csv')
ev=json.loads((out/'sources.json').read_bytes())
assert len(rows)==3 and len(scores)==30
assert len(set(ev['channels']['joint_names']))==len(set(ev['channels']['motor_ids']))==14
assert {r['arm'] for r in rows}==set(cfg['arms'])
for r in rows:
    a=r['arm']
    voltage,ticks=cfg['arms'][a]
    assert int(r['worlds'])==896 and int(r['steps'])==0 and int(r['compared_states'])==32
    assert round(float(r['configured_voltage']),5)==voltage and int(r['lag_ms'])==4*ticks
    assert int(r['changed_supply_count'])==896*(a=='supply')
    group=[v for v in scores if v['arm']==a]
    assert len(group)==len({v['role'] for v in group})==10 and len({v['model_sha256'] for v in group})==9
    assert float(r['max_error'])==max(float(v['max_error']) for v in group)
    assert all({(v['role'],v['model_sha256']) for v in group}==
        {(v['role'],v['model_sha256']) for v in scores if v['arm']==b} for b in cfg['arms'])
    print(a,voltage,'V',4*ticks,'ms',r['max_error'])
print('Verified 3 setups, 9 distinct models, 14 motor channels, 0 physical steps')
