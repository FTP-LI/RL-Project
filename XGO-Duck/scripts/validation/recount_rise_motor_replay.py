"""Verify solver data, compare six within-group pairs per source and match rows by content before comparing their forces."""
from pathlib import Path
import csv,hashlib,json,itertools,io,sys
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-motor-replay'
def read(p):return json.loads(p.read_bytes())
def emit(file,rows):
    buf=io.StringIO();wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    if '--write' in sys.argv:(out/file).write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert (out/file).read_text(encoding='utf8')==buf.getvalue()
meta=read(out/'receipt.json')
assert len(meta['replays'])==12 and meta['controls']==24 and meta['physics_ms']==4
assert not meta['learning_updates'] and not meta['hardware_io']
snap=read(out.parent/'rise-wait-transfer/receipt.json')['snapshots']['297-high']
assert meta['snapshot']==snap['proof']['physical'] and meta['snapshot']['counters']==[348,1740]
assert len({r['received'] for r in meta['replays']})==1
with np.load(out.parent/'rise-wait-transfer/297-high.npz') as f:
    q=f['q'][0,0];v=f['v'][0,0];targets=f['received'][0,:2]
traces=[];signals=[]
groups=[x['track'] for x in meta['replays']]
assert groups==[0,1,3,3,1,0,1,0,3,3,0,1]
src=out.parent/'rise-contact-split'
prior=read(src/'receipt.json')
assert prior['raw_sha']==meta['raw_sha'] and prior['replays'][0]['received']==meta['replays'][0]['received']
refs={}
for a in (1,3):
    reference=src/f'repeat-{a}.npz'
    assert hashlib.sha256(reference.read_bytes()).hexdigest()==prior['replays'][a-1]['sha']
    with np.load(reference) as z:refs[a]=dict(z)

for r in meta['replays']:
    file=out/r['file']
    assert hashlib.sha256(file.read_bytes()).hexdigest()==r['sha'] and r['physical']==meta['snapshot']['state_sha256']
    with np.load(file) as f:z=dict(f)
    np.testing.assert_array_equal(q,z['start_qpos'])
    np.testing.assert_array_equal(v,z['start_qvel'])
    np.testing.assert_array_equal(targets,z['received'])
    for j in range(2):
        np.testing.assert_array_equal(z[f'refresh{j}_qvel'],z[f'post{5*j+4}_qvel'])
    for t in range(10):
        pre=z[f'pre{t}_ctrl'];post=z[f'post{t}_ctrl'];raw=z[f'native{t}']
        expected=refs[r['track']][f'pre{t}_ctrl'] if r['track'] else raw
        np.testing.assert_array_equal(pre,expected)
        np.testing.assert_array_equal(pre,post)
        signals.append(dict(run=len(traces)+1,track=r['track'],ms=t*4,max_override=float(abs(pre-raw).max()),
            max_to_1=float(abs(pre-refs[1][f'pre{t}_ctrl']).max()),max_to_3=float(abs(pre-refs[3][f'pre{t}_ctrl']).max())))
    traces.append(z)
def keyed(z,tag,keys):
    arr=np.column_stack([z[tag+'_'+k] for k in keys])
    return list(map(tuple,arr))
pairs=[];detail=[];group=[]
clock=[('start',0)]
for i in range(10):
    clock.extend([('pre'+str(i),i*4),('post'+str(i),4*(i+1))])
    if i in (4,9):clock.append(('refresh'+str(i//5),4*(i+1)))
for i,j in itertools.combinations(range(12),2):
    if groups[i]!=groups[j]:continue
    a,b=traces[i],traces[j]
    rows=[]
    for tag,t in clock:
        def diff(field,keys=slice(None)):
            x=abs(a[tag+'_'+field].astype(float).ravel()[keys]-b[tag+'_'+field].astype(float).ravel()[keys])
            return float(x.max())
        row=dict(track=groups[i],pair=f'{i+1}-{j+1}',step=tag,ms=t,position=diff('qpos'),body=diff('qvel',slice(3,6)),joints=diff('qvel',slice(6,None)),
                 ctrl=diff('ctrl'),actuator=diff('qfrc_actuator'),smooth=diff('qfrc_smooth'),constraint=diff('qfrc_constraint'),
                 accel=diff('qacc'),warm=diff('qacc_warmstart'),same_contact='',rows_equal='',reordered='',force_delta='')
        if tag in ('start','pre0'):
            assert not any(row[field] for field in ['position','body','joints','ctrl','actuator','smooth','constraint','accel','warm'])
        if tag.startswith(('post','refresh')):
            x,y=[keyed(z,tag,['geom','pos','dist']) for z in (a,b)]
            row['same_contact']=int(sorted(x)==sorted(y))
            x,y=[keyed(z,tag,['row_type','row_J','row_D','row_aref','row_vel']) for z in (a,b)]
            same=sorted(x)==sorted(y)
            row['rows_equal']=int(same)
            if same and len(set(x))==len(x) and x:
                order=[y.index(v) for v in x]
                row['reordered']=sum(idx!=k for idx,k in enumerate(order))
                row['force_delta']=float(abs(a[tag+'_row_force'].astype(float)-b[tag+'_row_force'][order].astype(float)).max())
        rows.append(row)
    detail.extend(rows)
    def first(field,threshold=0):
        return next((v['step'] for v in rows if v[field]>threshold),'')
    pairs.append(dict(track=groups[i],pair=rows[0]['pair'],input=first('ctrl'),constraint=first('constraint'),body=first('body'),
        body_over_tol=first('body',2e-5),joint=first('joints'),ctrl_at_20=rows[10]['ctrl'],body_at_20=rows[10]['body'],
        head20=int(a['refresh0_head']!=b['refresh0_head']),head40=int(a['refresh1_head']!=b['refresh1_head'])))
for i,z in enumerate(traces):
    group.append(dict(run=i+1,track=groups[i],head20=int(z['refresh0_head']),head40=int(z['refresh1_head']),
        speed20=float(np.linalg.norm(z['refresh0_qvel'][3:6])),speed40=float(np.linalg.norm(z['refresh1_qvel'][3:6])),
        contacts4=len(z['post0_geom']),constraints4=len(z['post0_row_type'])))
assert len(pairs)==18 and len(signals)==120
emit('signals.csv',signals)
emit('summary.csv',group);emit('pairs.csv',pairs);emit('detail.csv',detail)
print('Verified',len(traces),'replays,',len(pairs),'pairs and',len(detail),'solver comparisons')
