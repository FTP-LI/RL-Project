"""Recreate the timing comparison from public CSVs. No simulator or packages needed."""
import csv,math
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-yaw-window'
def load(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
rows=load('angles.csv')
events=load('events.csv')
assert len(events)==18
for e in events:
    r=[x for x in rows if (x['role'],x['world'])==(e['role'],e['world'])]
    entry=int(e['entry'])
    assert [int(x['k']) for x in r]==list(range(entry-5,551))
    assert all(int(x['offset'])==int(x['k'])-entry for x in r)
    for x in r:assert abs(math.sqrt(sum(float(x['w'+axis])**2 for axis in 'xyz'))-float(x['speed']))<3e-6
    high=[int(x['k']) for x in r[5:] if float(x['speed'])>1.]
    loss=next((x['k'] for x in r[5:] if x['left']=='0' or x['right']=='0'),'')
    assert loss==e['first_loss'] and high[-1]==int(e['last_speed_gt1'])
    assert high[-1]-entry==int(e['last_relative'])
    assert sum(k>=401 for k in high)==int(e['speed_misses_401_550'])
    if e['role']!='early-integral':continue
    print(e['world'],'entry',entry,'last >1',high[-1],'offset',high[-1]-entry,'misses',e['speed_misses_401_550'])
    if e['world']!='297':continue
    assert [k for k in high if k>=401]==list(range(403,410))
    v={int(x['k']):x for x in r}
    def f(k,key):return float(v[k][key])
    turn=max(k for k in range(entry+1,404) if f(k,'wz')<0<=f(k-1,'wz'))
    low=min(range(turn-3,turn+1),key=lambda k:f(k,'right_target'))
    bottom=min(range(turn,404),key=lambda k:f(k,'right_angle'))
    assert all(f(k,'wz')<0 for k in range(turn,410))
    assert (low,turn,bottom)==(395,397,399)
    print('297 right target minimum',low,'body z sign change',turn,'right hip local minimum',bottom)
print('Verified',len(events),'traces')
