"""Summarize contacts and cumulative yaw impulse by sole quadrant."""
from pathlib import Path
import csv,io,sys
root=Path(__file__).resolve().parents[2]/'records/reports'
out=root/('rise-patch-pair' if '--ankle' in sys.argv else 'rise-sole-patch')
src=out if '--ankle' in sys.argv else root/'rise-early-pair'
def table(path):
    with path.open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader()
    for r in rows:w.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in r.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
forces=table(out/'feet.csv')
assert not any(int(x['uncertain']) for x in forces)
balance={(r['tag'],r['arm'],int(r['ms'])):float(r['left']) for r in table(src/'impulse.csv')}
samples=[];pairs=[]
zones=['front_inner','front_outer','rear_inner','rear_outer']
for tag in ['439','677','223','465']:
    for rep in 'ab':
        arms=['original-'+rep,'alternate-'+rep]
        rows=[[r for r in forces if (r['tag'],r['arm'])==(tag,arm)] for arm in arms]
        for i in range(2):assert [int(r['ms']) for r in rows[i]]==list(range(4,201,4))
        def support(r):
            return '+'.join(n for n in zones if float(r[n+'_N'])>0) or 'none'
        def change(test):
            return next((int(a['ms']) for a,b in zip(*rows) if test(a,b)),'')
        first=change(lambda a,b:support(a)!=support(b))
        first_both=change(lambda a,b:float(a['normal'])>0 and float(b['normal'])>0 and support(a)!=support(b))
        for n in [20,60,72,76,80,84,116,140,156,200]:
            d=dict(tag=tag,rep=rep,ms=n,first_difference=first,first_loaded_difference=first_both)
            for i,name in enumerate(['old','new']):
                sel=rows[i][:n//4];r=sel[-1]
                def front(x):return sum(float(x[z+'_N']) for z in zones[:2])
                d.update({name+'_support':support(r),name+'_span':r['width'],name+'_front':front(r),
                  name+'_left':float(r['normal']),name+'_front_ms':4*sum(front(x)>0 for x in sel),
                  name+'_empty_ms':4*sum(float(x['normal'])==0 for x in sel)})
                result=dict(tag=tag,arm=arms[i],ms=n,**{key:sum(float(x[key+'_J']) for x in sel) for key in zones})
                result['net']=sum(result[key] for key in zones)
                if n in (20,60,140,200):assert abs(result['net']-balance[tag,arms[i],n])<1e-6
                samples.append(result)
            for k in zones+['net']:d['diff_'+k]=samples[-1][k]-samples[-2][k]
            pairs.append(d)
assert len(pairs)==80
save('regions' if '--ankle' in sys.argv else 'summary',pairs);save('quadrants',samples)
print('Verified 80 paired contact windows and 64 left-foot impulse references')
