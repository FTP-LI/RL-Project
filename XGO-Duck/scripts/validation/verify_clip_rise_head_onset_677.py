"""Validate the temporal index, signed contact data, and examples used by the report."""
from force_rise_turn_wrench import read,sha
from pathlib import Path
import numpy as np,csv
out=Path(__file__).resolve().parents[2]/'records/reports/rise-head-onset-677'
v=read(out/'clip.json')
assert v['fps']==16
index=[]
for world,stills in [(677,[5,6,14,15,16]),(439,[14,15,16,19])]:
    for j in range(20):index.extend([[world,j]]*(14 if j in stills else 3))
assert v['timeline']==index
for file,h in v['hashes'].items():assert sha(out/file)==h
def get(f):
    with (out/f).open() as fp:return list(csv.DictReader(fp))
m=get('controls677.csv');s=get('solves677.csv')
for role in read(out/'results.json')['order']:
    a,=[r for r in m if r['role']==role and r['k']=='350']
    x,=[r for r in s if r['role']==role and r['ms']=='28']
    y,=[r for r in s if r['role']==role and r['ms']=='60']
    assert int(x['left_points'])==4 and abs(float(a['prior_exit_bw'])-float(y['head_bw']))<2e-8
    assert (float(x['left_max_x_mm'])<50)==(int(a['head_flag'])==1)==(float(a['head_bw'])>.10)
    assert (int(a['head_flag'])==1)==(role in ('live-c','ankle-b'))
with np.load(out/'ankle-a.npz') as a,np.load(out/'ankle-b.npz') as b:
    np.testing.assert_array_equal(a['trace'][5,:21],b['trace'][5,:21])
    assert (a['trace'][6,9:11]-b['trace'][6,9:11]==-2.**-24).all()
    assert a['trace'][6,10].view(np.int32)+1==b['trace'][6,10].view(np.int32)
print('Verified 219 frame indices, 8 aligned onset signatures and the single-precision knee increment')
