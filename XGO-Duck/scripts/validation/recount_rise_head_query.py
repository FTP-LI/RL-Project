"""Pair native contact sets, independent of the order of GPU slots and constraint IDs."""
from pathlib import Path
import json,sys,hashlib,gzip,io,csv,collections
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-head-query'
src=out.parent/'rise-load-timing'
raw=root/'records/evaluations/rise-head-query'
spec=json.loads((root/'configs/experiments/rise_head_query.json').read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check(f):
    assert sha(f)==spec['sources'][f.relative_to(root).as_posix()],f
    return f
meta=json.loads(check(src/'receipt.json').read_bytes())
def load(tag):
    f=src/(tag+'.npz');assert sha(f)==meta['traces'][tag]
    with np.load(f) as z:return dict(z)
def read_csv(f):
    with f.open(encoding='utf8') as fp:return list(csv.DictReader(fp))
def emit(file,rows):
    buf=io.StringIO();writer=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k:(round(float(v),9) if isinstance(v,(float,np.floating)) else v) for k,v in row.items()})
    file=out/(file+'.csv')
    if '--export' in sys.argv:file.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert file.read_text(encoding='utf8')==buf.getvalue(),file
def main():
    f=out/'native.json.gz'
    if '--export' in sys.argv:
        data=json.loads(gzip.decompress((raw/f.name).read_bytes()))
        data.pop('proof')
        f.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
    data=json.loads(gzip.decompress(f.read_bytes()))
    assert data['steps']==0 and data['clock']==[175,875] and data['source']==meta['traces']
    assert [x['shift'] for x in data['queries']]==spec['shifts']==[0,1,1,0]
    table={tag:load(tag) for tag in meta['traces']}
    expected={(int(tag),j,t) for tag,z in table.items() for j in range(len(z['q'])) for t in range(51)}
    ref={(r['tag'],r['arm'],int(r['end_ms'])):r for r in read_csv(check(out.parent/'rise-contact-phase/head.csv'))}
    sets=[]
    for run in data['queries']:
        points={};limits={}
        assert len(run['frames'])==len(expected)==1326
        for w,j,t,n,x,y in run['frames']:
            key=w,j,t
            assert key in expected and key not in points
            state=table[str(w)]
            off=state['q'][j,0,:2].round()*run['shift']
            assert [x,y]==off.tolist()
            a=state['sub'][j,t,:2] if t<50 else state['q'][j,10,:2]
            np.testing.assert_array_equal((a-off).astype(float)+off,a)
            points[key]=[];limits[key]=n
        for w,j,t,g,x,y,z,d,ad,width in run['hits']:
            assert np.isfinite([x,y,z,d]).all() and ad<limits[w,j,t] and width>=1
            points[w,j,t].append((g,x,y,z,d,ad>=0,width))
        sets.append({k:sorted(v) for k,v in points.items()})
    assert sets[0]==sets[3] and sets[1]==sets[2]
    rows=[];counts=[]
    for tag,snap in meta['snapshots'].items():
        z=table[tag]
        for j,arm in enumerate(snap['order']):
            frame=[]
            for t in range(51):
                key=int(tag),j,t
                a,b=sets[0][key],sets[1][key]
                end=4*(t+1)
                if t<50:
                    h=ref[tag,arm,end];gap=float(h['before_um'])
                    load0=float(z['sub'][j,t,47]);assert abs(load0-float(h['head_bw']))<1e-7
                    assert int(h['k'])==snap['clock']+t//5
                else:
                    gap=float(ref[tag,arm,200]['after_um']);load0=None
                idx=t//5
                control=t%5==0
                r=dict(tag=tag,arm=arm,k=snap['clock']+idx,ms=4*t,cpu_um=gap,
                    points=len(a),active=sum(p[5] for p in a),min_um=min((p[4]*1e6 for p in a),default=''),
                    shifted=len(b),shift_active=sum(p[5] for p in b),shift_um=min((p[4]*1e6 for p in b),default=''),
                    force_end_ms=end if t<50 else '',historical_solve_bw=load0 if t<50 else '',
                    flag=int(z['head'][j,idx]) if control else '',control_bw=z['loads'][j,idx,0] if control else '',
                    handoff=int(z['offset'][j,idx]>=0) if control else '')
                rows.append(r);frame.append(r)
            first=frame[:50]
            counts.append(dict(tag=tag,arm=arm,changed_count=sum(r['points']!=r['shifted'] for r in frame),
                changed_presence=sum(bool(r['points'])!=bool(r['shifted']) for r in frame),
                changed_constraint=sum(bool(r['active'])!=bool(r['shift_active']) for r in frame),
                orig_force_miss=sum(bool(r['active'])!=(r['historical_solve_bw']>0) for r in first),
                shifted_force_miss=sum(bool(r['shift_active'])!=(r['historical_solve_bw']>0) for r in first),
                cpu_force_miss=sum((r['cpu_um']<0)!=(r['historical_solve_bw']>0) for r in first),
                control_flag_miss=sum(bool(r['points'])!=bool(r['flag']) for r in frame[::5])))
    assert len(rows)*4==spec['queries']
    emit('geometry',rows);emit('agreement',counts)
    print('Verified',len(rows)*4,'geometry queries, both repeated sets,',len(counts)*50,'historical loads.')
if __name__=='__main__':main()
