"""Audit the two-window trigger before and after the single policy-input change."""
from pathlib import Path
import json,csv,sys,io
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-left-knee-blend'
meta=json.loads((out/'receipt.json').read_bytes())
stand=np.float32(meta['stand'])
with (out/'commands.csv').open() as f:cmd={(r['tag'],r['arm'],int(r['k'])):r for r in csv.DictReader(f)}
rows=[]
for tag,snap in meta['snapshots'].items():
    with np.load(out/(tag+'.npz')) as z:
        for j,arm in enumerate(meta['order']):
            diff=abs(np.vstack([z['pre_policy'][-3:],z['policy'][j,:2]])+stand-
                     np.vstack([z['pre_target'][-3:],z['target'][j,:2]]))
            for n in [0,1]:
                k=snap['clock']+n
                m=cmd[tag,arm,k]
                delta=np.diff(diff[n:n+3][:,[3,12]],axis=0)
                flags=(delta>.04).all(axis=0)
                assert int(flags.any())==int(m['normal_switch'])
                rows.append(dict(tag=tag,arm=arm,k=k,modified=m['modified'],left_trigger=int(flags[0]),
                    right_trigger=int(flags[1]),left_3=float(diff[n,3]),left_2=float(diff[n+1,3]),
                    left_1=float(diff[n+2,3]),left_now=float(diff[n+3,3]),input_left=m['knee_input'],
                    left_yaw=m['sent_yaw']))
buf=io.StringIO();wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
dest=out/'switch.csv'
if '--write' in sys.argv:dest.write_text(buf.getvalue(),encoding='utf8',newline='\n')
assert dest.read_text(encoding='utf8')==buf.getvalue()
assert len(rows)==32
print('Verified 32 paired knee trigger windows across four restores per case')
