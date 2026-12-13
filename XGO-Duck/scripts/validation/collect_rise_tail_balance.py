"""Export one row per planned step after validating both independent recomputations."""
import csv,json
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
ir3=base/'records/reports/rise-tail-balance'
iw3=base/'records/evaluations/rise-tail-balance'
ic3=base/'configs/experiments/rise_tail_balance.json'
def table(name,rows):
 with (ir3/name).open("w",newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=rows[0],lineterminator='\n')
  w.writeheader()
  w.writerows(rows)
allrows=[];ss=[]
for role,w in json.loads(ic3.read_bytes())['cases']:
 stem=role+'-'+str(w)
 orig=list(csv.DictReader((iw3/(stem+'.csv')).open()))
 with np.load(iw3/(stem+'.npz')) as z,np.load(iw3/(stem+'-repeat.npz')) as y:
  np.testing.assert_array_equal(z['tail'],y['tail'])
 for variant,suffix in [('original','-repeat'),('repeat','-repeat'),('reserve','-reserve')]:
  data=list(csv.DictReader((iw3/(stem+suffix+'.csv')).open()))
  info=json.loads((iw3/(stem+suffix+'.json')).read_bytes())
  if variant=='original':
   assert len(orig)==len(data)
   for ro,rd in zip(orig,data):
    assert all(str(rd[k])==str(v) for k,v in ro.items())
    rd.update(ro)
  for row in data:
   row['group']=variant
   allrows.append({k:row[k] for k in 'role world group control left_floor_mm right_floor_mm head_floor_mm margin_mm support_ok static_ok peak_fraction limiting_motor maximum_joint_step_rad extra_self_mm planned_rearward_mm'.split()})
  info['group']=variant
  bad=[z for z in data if int(z['support_ok'])==0]
  info.update(first_bad=bad[0]['control'] if bad else '',geo_bad=len(bad),static_bad=sum(1-int(z['static_ok']) for z in data),
   low_left=min(float(t['left_floor_mm']) for t in data), low_right=min(float(t['right_floor_mm']) for t in data),
   min_margin=min(float(t['margin_mm']) for t in data),peak_motor_fraction=max(float(t['peak_fraction']) for t in data),
   max_extra_self_mm=max(float(t['extra_self_mm']) for t in data))
  ss.append(info)
  if variant=='reserve':print(stem,info['status'],info['first_bad'],info['geo_bad'],*[round(info[k],6) for k in ['low_left','low_right','joint_delta_rad','max_joint_step_rad','minimum_head_floor_mm','max_extra_self_mm']])
table('tail.csv',allrows)
table('plans.csv',ss)
print(len(allrows))
