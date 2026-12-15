"""Match archived geometric contacts across two query orders, horizontal translations and solved loads."""
from pathlib import Path
import numpy as np,csv,sys,io,gzip,json,hashlib
out=Path(__file__).resolve().parents[2]/'records/reports/rise-feedback-head'
p=out/'native.json.gz'
if '--export' in sys.argv:
    p.write_bytes((out.parents[1]/'evaluations'/out.name/p.name).read_bytes())
    (out/'native.sha256').write_bytes((hashlib.sha256(p.read_bytes()).hexdigest()+'\n').encode())
assert hashlib.sha256(p.read_bytes()).hexdigest()==(out/'native.sha256').read_text().strip()
m=json.loads(gzip.decompress(p.read_bytes()))
assert m['steps']==0 and m['clock']==[175,875]
cfg=json.loads((out.parents[2]/'configs/experiments/rise_feedback_head.json').read_bytes())
assert m['source']==cfg['traces']
rows=[];cache=[]
for n,q in enumerate(m['queries']):
    assert q['shift']==[0,1,1,0][n] and len(q['frames'])==198
    result={}
    for w,j,i,size,x,y in q['frames']:
        assert j in [1,2] and (w,j,i) not in result
        result[w,j,i]=dict(x=x,y=y,gaps=[])
    for w,j,i,g,x,y,z,gap,addr,dim in q['hits']:
        assert g==20
        result[w,j,i]['gaps'].append(gap)
    for entry in result.values():entry['gaps'].sort()
    cache.append(result)
assert cache[0]==cache[3] and cache[1]==cache[2]
with (out/'samples.csv').open() as fp:
    for x in csv.DictReader(fp):
        tag=x['tag'];i=(cfg['end'][tag]-cfg['first'][tag])*5+int(x['ms'])//4
        key=int(tag),1 if x['arm']=='a' else 2,i
        a,b=[q[key] for q in cache[:2]]
        assert a['x']==a['y']==0
        rows.append(dict(tag=tag,arm=x['arm'],ms=x['ms'],height_um=x['um'],normal_bw=x['head_bw'],
            count=len(a['gaps']),min_um=round(min(a['gaps'])*1e6,7) if a['gaps'] else '',
            shift_count=len(b['gaps']),shift_min_um=round(min(b['gaps'])*1e6,7) if b['gaps'] else '',dx=b['x'],dy=b['y']))
buf=io.StringIO();w=csv.DictWriter(buf,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
if '--export' in sys.argv:(out/'geometry.csv').write_bytes(buf.getvalue().encode())
assert (out/'geometry.csv').read_text(encoding='utf-8')==buf.getvalue()
for t in cfg['traces']:
    take=[x for x in rows if x['tag']==t and x['normal_bw']!='']
    print(t,len(take),*[sum((float(x['normal_bw'])>0)!=(x[col]>0) for x in take) for col in ('count','shift_count')],sum((x['count']>0)!=(x['shift_count']>0) for x in take))
print('Verified 792 queries on 198 poses')
