"""Compare same-state original control variability with each paired effect."""
from pathlib import Path
import csv,json,io,sys,hashlib
import numpy as np
reports=Path(__file__).resolve().parents[2]/'records/reports'
out=reports/'rise-patch-pair'
roots=[reports/'rise-early-pair',out]
zones=[reports/'rise-sole-patch',out]
def rows(f):
    with f.open() as h:return list(csv.DictReader(h))
def emit(name,table):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(table[0]),lineterminator='\n')
    w.writeheader()
    for r in table:w.writerow({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
meta=[json.loads((folder/'receipt.json').read_bytes()) for folder in roots]
assert meta[0]['snapshots']==meta[1]['snapshots']
order=meta[0]['order']
assert order==meta[1]['order']
arms=['original-a','original-b','alternate-a','alternate-b']
soles=[{(r['tag'],r['arm'],int(r['ms'])):r for r in rows(folder/'feet.csv')} for folder in zones]
summary=[{(r['tag'],r['arm']):r for r in rows(folder/'summary.csv')} for folder in roots]
motion=[{(r['tag'],r['arm'],int(r['ms'])):r for r in rows(folder/'motion.csv')} for folder in roots]
zoneset=['front_inner','front_outer','rear_inner','rear_outer']
def state(r):return '+'.join(n for n in zoneset if float(r[n+'_N'])>0) or 'none'
allrows=[];diffs=[];spans=[]
for tag in ['439','677','223','465']:
    q=[]
    for j,folder in enumerate(roots):
        file=folder/(tag+'.npz')
        assert hashlib.sha256(file.read_bytes()).hexdigest()==meta[j]['traces'][tag]
        with np.load(file) as z:q.append({k:z[k] for k in ['q','v','prev','received','normal','sub','contacts','load_newton','rot','com','loads','head','obs']})
    for field in ('q','v','prev','obs','head','loads','normal'):
        np.testing.assert_array_equal(q[0][field][:,0],q[1][field][:,0])
    for rep in 'ab':
        arm='original-'+rep
        i=order.index(arm)
        np.testing.assert_array_equal(q[0]['received'][i,0],q[1]['received'][i,0])
        def first(test):
            return next((ms for ms in range(4,201,4) if test(*[a[tag,arm,ms] for a in soles])),'')
        # Point order may differ between solves. Match positions before comparing force.
        def points(d):
            c=d['contacts'][i,0].astype(float)
            return np.array(sorted(map(tuple,c[c[:,0]>0])))
        x,y=map(points,q)
        np.testing.assert_array_equal(x[:,:4],y[:,:4])
        for name in ('com','rot'):np.testing.assert_array_equal(q[0][name][i,0],q[1][name][i,0])
        def first_over(channel,tol):
            return next((4*(i+1) for i,v in enumerate(channel) if v>tol),'')
        err=np.abs(q[0]['load_newton'][i].astype(float)-q[1]['load_newton'][i].astype(float))
        spans.append(dict(tag=tag,rep=rep,contacts=len(x),position_error=abs(x[:,:4]-y[:,:4]).max(),
             first_force_error=abs(x[:,4:7]-y[:,4:7]).max(),first_left_error=err[0,2],
             first_total_error=err[0,0],left_01N=first_over(err[:,2],.1),total_01N=first_over(err[:,0],.1),first_region_difference=first(lambda a,b:state(a)!=state(b)),
             first_front_difference=first(lambda a,b:('front' in state(a))!=('front' in state(b))),
             first_load_01N=first(lambda a,b:abs(float(a['normal'])-float(b['normal']))>.1)))
    for j,label in enumerate(['hip','ankle']):
        for arm in arms:
            series=[soles[j][tag,arm,ms] for ms in range(4,201,4)]
            def close(ms):return series[ms//4-1]
            def front(r):return float(r['front_inner_N'])+float(r['front_outer_N'])
            def time(cond):return 4*sum(bool(cond(r)) for r in series)
            score=summary[j][tag,arm]
            r=dict(tag=tag,test=label,arm=arm,applied=score['steps_changed'],at80=state(close(80)),
                   front80=front(close(80)),left116=float(close(116)['normal']),at156=state(close(156)),
                   front_ms=time(lambda x:front(x)>0),front_1N_ms=time(lambda x:front(x)>=1),
                   empty_ms=time(lambda x:int(x['count'])==0),narrow_ms=time(lambda x:x['width']!='' and float(x['width'])<2),
                   front_J=sum(float(x['front_inner_J'])+float(x['front_outer_J']) for x in series),
                   left_J=sum(float(x['impulse']) for x in series),spin60=abs(float(motion[j][tag,arm,60]['spin'])),
                   spin200=abs(float(motion[j][tag,arm,200]['spin'])),tilt401=float(score['tilt401']),good=int(score['stable']))
            allrows.append(r)
        for key in ['front80','left116','front_ms','front_1N_ms','empty_ms','narrow_ms','front_J','left_J','spin60','spin200','tilt401','good']:
            a,b,c,d=[r[key] for r in allrows[-4:]]
            orig=[r[key] for r in allrows if r['tag']==tag and r['arm'].startswith('original')]
            diffs.append(dict(tag=tag,test=label,metric=key,a=c-a,b=d-b,original_span=max(orig)-min(orig)))
for r in diffs:
    orig=[v[r['metric']] for v in allrows if v['tag']==r['tag'] and v['arm'].startswith('original')]
    assert len(orig)==4
    r['original_span']=max(orig)-min(orig)
    r['same_direction']=int(r['a']*r['b']>0)
    r['both_beyond_span']=int(r['same_direction'] and min(abs(r['a']),abs(r['b']))>r['original_span'])
assert len(allrows)==32 and len(diffs)==96 and len(spans)==8
for name,rows in [('cross',allrows),('effects',diffs),('repeat',spans)]:emit(name,rows)
print('Verified same inputs for all four snapshots, 32 outcomes, 96 paired metrics and 8 original comparisons')
