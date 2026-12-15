"""Compare the two recorded paths up to the earlier admission. No physics stepping."""
from pathlib import Path
from math import comb
import numpy as np,hashlib,json,csv,sys,io
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-feedback-head'
old=out.parent/'rise-knee-feedback'
def load(p,digest):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
    with np.load(p) as z:return dict(z)
cfg=json.loads((root/'configs/experiments/rise_feedback_head.json').read_bytes())
f=load(out/'head.npz',cfg['head'])
assert f['names'][11:15].tolist()==['robot/neck_pitch','robot/head_pitch','robot/head_yaw','robot/head_roll']
def emit(name,rows):
    buf=io.StringIO();wr=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');wr.writeheader()
    for x in rows:wr.writerow({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in x.items()})
    dest=out/(name+'.csv')
    if '--write' in sys.argv:dest.write_bytes(buf.getvalue().encode())
    assert dest.read_text(encoding='utf8')==buf.getvalue()
def terms(arr):
    return np.array([sum((arr[m|bit]-arr[m])/(4*comb(3,m.bit_count())) for m in range(16) if not m&bit) for bit in (1,2,4,8)])
rows=[];effects=[];first=[]
for t,h in cfg['traces'].items():
    z=load(old/(t+'.npz'),h)
    X=z['sub'][1:3].astype(float);n=5*(cfg['end'][t]-cfg['first'][t])+1
    V=f[t+'_grid']*1e6;J=f[t+'_jac'];Q=f[t+'_q']
    assert V.shape==(n,16)
    np.testing.assert_array_equal(z['ticks'][1:3,:n],np.tile(np.arange(n)//5+cfg['first'][t],(2,1)))
    detected=False
    for i in range(n):
        ms=4*(i-n+1)
        g=f[t+'_up'][2*i:2*i+2]@f['points'].T+f[t+'_z0'][2*i:2*i+2,None]
        height=g.min(1)*1e6;vertex=g.argmin(1)
        np.testing.assert_allclose(height,V[i,[0,-1]],atol=1e-8)
        vel=[]
        for a in range(2):
            raw=X[a,i,:21].copy();raw[3:7]/=np.linalg.norm(raw[3:7])
            np.testing.assert_allclose(Q[2*i+a],raw,atol=1e-12,rtol=0)
            v=J[2*i+a]*X[a,i,21:41]*1000
            parts=np.array([v[2],v[3:6].sum(),v[11],v[12:15].sum()])
            assert abs(parts.sum()-v.sum())<1e-9
            vel.append(parts)
            rows.append(dict(tag=t,arm='ab'[a],ms=ms,step=i//5+cfg['first'][t],vertex=vertex[a],um=height[a],
                mm_s=v.sum(),heave=v[2],rotation=parts[1],neck=v[11],head=parts[3],head_bw=X[a,i,47] if i<n-1 else ''))
        parts=terms(V[i]);diff=vel[1]-vel[0]
        assert abs(parts.sum()-np.diff(height)[0])<1e-8
        gap=X[1,i,47]-X[0,i,47]
        rec=dict(tag=t,ms=ms,step=i//5+cfg['first'][t],vertex_a=vertex[0],vertex_b=vertex[1],um_a=height[0],um_b=height[1],
            delta_um=height[1]-height[0],at_a_um=(g[1,vertex[0]]-g[0,vertex[0]])*1e6,
            at_b_um=(g[1,vertex[1]]-g[0,vertex[1]])*1e6,delta_mm_s=diff.sum(),load_gap=gap if i<n-1 else '')
        for j,k in enumerate(['heave','rotation','neck','head']):
            rec[k+'_um']=parts[j];rec[k+'_mm_s']=diff[j]
        effects.append(rec)
        if i<n-1 and not detected and abs(gap)>.05:
            detected=True;first.append(rec)
    assert detected==(t in ('297','677'))
emit('samples',rows);emit('diff',effects);emit('first',first)
print('Checked',len(rows),'head points and',16*len(effects),'pose combinations')
