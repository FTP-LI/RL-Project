"""Audit the left knee clock up to the recorded transfer. Never use the post-transfer state."""
import csv
import io
import json
import math
from pathlib import Path
import sys

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-knee-clock'
scale=json.loads((base/'configs/experiments/stand_servo_resolution.json').read_bytes())['M_N']
assert scale==4095
tick=math.tau/scale
modes=['raw','rounded','plus_tick','minus_tick','late20','rounded_late20']

def load(name):
    with (out/name).open(encoding='utf8') as f:
        return [r for r in csv.DictReader(f) if r['role']=='knee-clock']

def compare(name,rows):
    f=out/name
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    if '--write' in sys.argv:
        f.write_text(buf.getvalue(),encoding='utf8',newline='')
    assert f.read_text(encoding='utf8')==buf.getvalue()

observations={(int(r['world']),int(r['k'])):r for r in load('loads.csv')}
events=load('handoff.csv')
assert len(events)>0 and len(events)==len(set(x['world'] for x in events))
results=[]
summary=[]
for mode in modes:
    changed=earlier=later=unknown=0
    for event in events:
        world=int(event['world'])
        start=int(event['eligible'])
        end=int(event['entry'])
        true_delay=int(event['delay'])
        assert 1<=true_delay<=4 and end>=start+true_delay
        def sample(k):
            age=int(mode in ('late20','rounded_late20'))
            angle=float(observations[world,k-age]['left_knee'])
            if mode in ('rounded','rounded_late20'):
                return round(angle/tick)*tick
            return angle+tick*((mode=='plus_tick')-(mode=='minus_tick'))
        elapsed=entry=None
        for k in range(start+1,end+1):
            if elapsed is None and (sample(k)>=.705 or k-start==4):
                elapsed=k-start
            if elapsed is not None and int(observations[world,k]['ready']):
                entry=k
                break
        if mode=='raw':
            assert (elapsed,entry)==(true_delay,end)
        # A later command would leave the recorded path. Report the direction only.
        changed+=int(elapsed!=true_delay)
        unknown+=int(elapsed is None)
        earlier+=int(entry is not None and entry<end)
        later+=int(entry is None)
        results.append(dict(mode=mode,world=world,start=start,delay=true_delay,replay_delay=elapsed,
             entry=end,replay_entry=entry,change='later' if entry is None else 'earlier' if entry<end else 'same',
             baseline_clock_angle=f"{sample(start+true_delay):.8f}"))
    summary.append(dict(mode=mode,events=len(events),timer_changed=changed,timer_open=unknown,
                        earlier=earlier,same=len(events)-earlier-later,later=later))
compare('readback.csv',results)
compare('sensitivity.csv',summary)
print('Verified',len(events),'recorded handoffs in',len(modes),'left-knee readback conditions')
