"""Resolve observed velocity increments into contact, smooth and constraint terms."""
from pathlib import Path
import csv,hashlib,io,json,sys
import numpy as np

out=Path(__file__).resolve().parents[2]/'records/reports/rise-neck-force'
prev=out.parent/'rise-neck-tick'
info=json.loads((out/'receipt.json').read_bytes())
assert info['controls']==32 and len(info['replays'])==16
assert info['geom']=={'12':'robot/ankle_left','20':'robot/jaw_soft','30':'robot/ankle_right'}
arms=['original-a','alternate-a','alternate-b','original-b']
tags=['297-low','297-high','439','677']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def emit(name,items):
    buf=io.StringIO()
    cw=csv.DictWriter(buf,fieldnames=items[0],lineterminator='\n')
    cw.writeheader()
    for row in items:
        cw.writerow({k:round(float(x),9) if isinstance(x,(float,np.floating)) else x for k,x in row.items()})
    file=out/(name+'.csv')
    if '--write' in sys.argv:file.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert file.read_text(encoding='utf8')==buf.getvalue()
samples=[];diff=[];summary=[]
for t,tag in enumerate(tags):
    with np.load(prev/(tag+'.npz')) as data:
        rows={}
        for j,arm in enumerate(arms):
            rec=info['replays'][4*t+j]
            assert (rec['tag'],rec['arm'])==(tag,arm)
            path=out/rec['file']
            assert sha(path)==rec['sha']
            with np.load(path) as archive:
                z=dict(archive)
            np.testing.assert_array_equal(z['received'],data['received'][j,:2])
            for var,key in [('qpos','q'),('qvel','v')]:
                np.testing.assert_array_equal(z['start_'+var],data[key][j,0])
            assert rec['physical']==info['replays'][4*t]['physical']
            assert rec['applied']==([rec['start']] if 'alternate' in arm and tag!='677' else [])
            for i in range(10):
                def get(k):return z[f'post{i}_'+k].astype(float)
                v0=z[f'pre{i}_qvel'];v1=get('qvel')
                if i:np.testing.assert_array_equal(v0,z[f'post{i-1}_qvel'])
                J=get('row_J');f=get('row_force');kind=get('row_type')
                assert set(kind)<={1,3,6}
                residual=abs(J.T@f-get('qfrc_constraint')).max()
                assert residual<1e-5
                M=get('M')
                assert np.array_equal(M,M.T) and np.linalg.eigvalsh(M).min()>0
                geom=get('geom').astype(int);address=get('efc_address').astype(int)
                assert np.all(geom[:,0]==0) and set(geom[:,1])<={12,20,30}
                assert np.array_equal(np.sort(address.ravel()),np.flatnonzero(kind==6))
                r=dict(tag=tag,arm=arm,start_ms=i*4,end_ms=i*4,
                       rate=v1[11],pitch=v1[4],angle=get('qpos')[12],torque=get('qfrc_actuator')[11],
                       neck_acc=get('qacc')[11],pitch_acc=get('qacc')[4],constraint_error=residual)
                r['end_ms']+=4
                # M is the recorded inertia at the solver state. All terms are
                # simultaneous, so they quantify the balance, not independent edits.
                terms={'motor':get('qfrc_actuator'),'free':get('qfrc_smooth')-get('qfrc_actuator')}
                for code,name in [(1,'friction'),(3,'limit')]:
                    terms[name]=J[kind==code].T@f[kind==code]
                for g,name in [(12,'left'),(20,'head'),(30,'right')]:
                    pick=geom[:,1]==g;ix=address[pick].ravel()
                    terms[name]=J[ix].T@f[ix]
                    r[name+'_N']=terms[name][2]
                    r[name+'_points']=int(pick.sum())
                r['head_dist_um']=float(min(get('dist')[geom[:,1]==20])*1e6) if r['head_points'] else ''
                dv=.004*np.linalg.solve(M,np.stack(list(terms.values()),axis=1))
                for axis,k in [('neck',11),('body',4)]:
                    for m,name in enumerate(terms):r[axis+'_'+name]=dv[k,m]
                    r[axis+'_dv']=v1[k]-v0[k]
                    r[axis+'_solver']=.004*get('qacc')[k]-dv[k].sum()
                    r[axis+'_integration']=r[axis+'_dv']-.004*get('qacc')[k]
                    assert abs(r[axis+'_integration'])<.00006 and abs(r[axis+'_solver'])<.003
                r['previous_rate_error']=abs(v1[11]-data['sub'][j,i,1])
                rows[arm,i]=r;samples.append(r)
        for rep in 'ab':
            for i in range(10):
                a,b=[rows[g+'-'+rep,i] for g in ['original','alternate']]
                delta={k:b[k]-a[k] for k in a if k not in ['tag','arm','head_dist_um','start_ms','end_ms']}
                row=dict(tag=tag,rep=rep,end_ms=a['end_ms'],old_points=a['head_points'],new_points=b['head_points'],**delta)
                if i==3:
                    assert abs(delta['neck_solver'])+abs(delta['neck_integration'])<.0003
                    assert (delta['rate']<-.05)==(tag=='297-high')
                    assert (a['head_points'],b['head_points'])=={'297-high':(1,0),'439':(0,0),'297-low':(0,0),'677':(2,2)}[tag]
                    summary.append(dict(tag=tag,rep=rep,rate12=diff[-1]['rate'],rate16=delta['rate'],
                        **{k:row[k] for k in ['old_points','new_points','torque','head_N','left_N','right_N','neck_head','neck_left','neck_right','neck_motor','neck_friction','neck_limit','neck_free','neck_solver','neck_integration','neck_dv','body_dv','pitch']}))
                diff.append(row)
assert len(samples)==160 and len(diff)==80 and len(summary)==8
emit('steps',samples);emit('pairs',diff);emit('summary',summary)
print('Verified 16 restores, 160 solver steps, 80 differences and eight 12-16 ms balances')
