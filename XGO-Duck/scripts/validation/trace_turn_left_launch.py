"""Match controls by command number and separately by first loss of each foot's contact."""
from pathlib import Path
import csv,json,hashlib,numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/turn-left-launch'
RAW=ROOT/'records/evaluations'
def read(p):return json.loads(p.read_bytes())
def verify(p,h):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h,p
    return p
def table(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    g=read(ROOT/'project.json')['goal_execution']
    node=g['walk_stance_route']
    src=RAW/'walk-stance-route'
    ledger=read(verify(src/'collection.json',node['collection_sha256']))
    plan=read(verify(src/'protocol.json',node['protocol_sha256']))
    ids=plan['seven_command']['groups']['turn-left']
    addr=ledger['qpos_joint_addresses']
    cap=g['turn_left_instant']
    prev=read(verify(ROOT/cap['decision'],cap['decision_sha256']))
    results=[];frames=[];entry=[];poses={}
    for role,b in ledger['branches'].items():
        for arm in ('full','paired'):
            full=arm=='full'
            d=src/role if full else RAW/'roll-stance-amplitude/candidate-a'/role/'instant-cap'
            if full:
                files={v['file']:v['sha256'] for v in b['chunks'] if v['last']>1125}
                meta=next(v for v in b['boundaries'] if v['control']==1125)
                first=np.load(verify(d/meta['file'],meta['sha256']))
                y=np.load(verify(d/'yaw-limit.npz',b['turn_limit_sha256']))['data']
            else:
                receipt=read(d/'receipt.json')
                score=read(verify(d/'result.json',prev['results'][role]['sha256']))
                assert score['snapshot_sha256']==receipt['snapshot_sha256']
                files=receipt['files'];first=np.load(d/'readback-1125.npz')
                y0=np.load(d/'turn.npz')
                y=np.stack([y0['request'],y0['actual'],y0['request']!=y0['actual']],axis=2)
                h=read(d.parent/'entry/proof.json')['boundary.npz']
                start=np.load(verify(d.parent/'entry/boundary.npz',h))['qpos'][ids]
            parts=[]
            for name in sorted(files):
                with np.load(verify(d/name,files[name])) as z:
                    keep=z['control']>1125 if full else slice(None)
                    if full and 1125 in z['control']:start=z['qpos'][z['control']==1125][0,ids]
                    part={key:z[key][keep][:,ids] for key in ('qpos','angular_velocity','original_feet')}
                    if not full:part['axis']=z['actor_axes'][:,ids,2]
                    parts.append(part)
            t={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
            n=first['mode'][ids]==2
            assert (np.minimum(y[:,n,0],np.float32(.8))==y[:,n,1]).all()
            if not full:np.testing.assert_array_equal(y[:,:,1],t['axis'][50:])
            assert t['qpos'].shape==(1000,128,21)
            for j in np.flatnonzero(n):
                w=ids[j];axis=first['actor_input'][w,50]
                feet=t['original_feet'][:,j];yaw=t['angular_velocity'][:,j,2];q=t['qpos'][:,j,addr]
                def event(mask,base=1125):
                    return int(base+np.flatnonzero(mask)[0]) if mask.any() else ''
                left=event(~feet[:,0]);right=event(~feet[:,1]);both=feet.all(1)
                results.append(dict(arm=arm,role=role,world=w,first_axis=axis,first_limit=event(y[:,j,2]>0,1175),
                    limits=int(y[:,j,2].sum()),left=left,right=right,dual50=int(both[:50].sum()),dual100=int(both[:100].sum()),
                    dual=int(both.sum()),yaw50=yaw[:50].mean(),yaw2=yaw[50:100].mean(),yaw=yaw.mean(),rk100=q[99,12]))
                if w!=325:continue
                assert role=='selected-first'
                poses[arm]=np.concatenate([start[None,j],t['qpos'][:,j]])
                for i,name in enumerate(plan['walking']['joint_names']):
                    entry.append(dict(arm=arm,joint=name,position=start[j,addr[i]],raw=first['raw'][w,i],target=first['actual_target' if full else 'processed'][w,i]))
                for a in range(1000):
                    k=1125+a
                    frames.append(dict(arm=arm,k=k,state=k+1,left=int(feet[a,0]),right=int(feet[a,1]),yaw=yaw[a],
                        input_after=y[a-50,j,1] if a>=50 else (axis if a==0 else ''),
                        limited=int(a>=50 and y[a-50,j,2]>0),from_left=k-left if left else '',from_right=k-right if right else '',
                        **dict(zip(plan['walking']['joint_names'],q[a]))))
                print(results[-1])
    table(OUT/'turns.csv',results);table(OUT/'signals.csv',frames);table(OUT/'entry.csv',entry)
    np.savez_compressed(OUT/'poses.npz',**poses)
if __name__=='__main__':main()
