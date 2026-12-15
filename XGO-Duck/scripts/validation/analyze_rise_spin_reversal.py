"""Align direction changes and split each vertical moment into pressure-centre and force terms."""
from response_rise_ankle_ninth import read,load,solve,rotation
from force_rise_turn_wrench import check
from pathlib import Path
import numpy as np
import sys,csv
home=Path(__file__).resolve().parents[2]
out=home/'records/reports/rise-spin-reversal'
prev=out.parent/'rise-ankle-ninth'
meta=read(prev/'receipt.json')
names=read(prev.parent/'rise-load-timing/receipt.json')['names']
def cross(p,f):return p[:,0]*f[:,1]-p[:,1]*f[:,0]
def components(z,h):
    sample=z['sub'][h];rot=rotation(sample[:,3:7].astype(float))
    angle=np.arctan2(rot[:,1,0],rot[:,0,0])
    sn,cs=np.sin(angle),np.cos(angle)
    def local(x,y):return np.stack([x*cs+y*sn,-x*sn+y*cs],-1)
    data=solve(dict(q=sample[:,:21],contacts=z['contacts'][h],count=z['count'][h],
        constraint=z['constraint'][h],com=z['com'][h],normal=z['load_newton'][h]))
    fields={}
    for foot in ['left','right']:
        p=local(data[foot+'_x_mm'],data[foot+'_y_mm'])
        f=local(data[foot+'_Fx_N'],data[foot+'_Fy_N'])
        direct=data[foot+'_couple_Nm']*1000
        torque=data[foot+'_Nm']*1000
        live=data[foot+'_N']>0
        np.testing.assert_allclose((cross(p,f)+direct)[live],torque[live],atol=1.e-7)
        fields[foot]=dict(p=p,f=f,torque=torque,couple=direct,load=data[foot+'_N'])
    return fields,data['total_Nm']*1000
def main():
    step_rows=[];xy_rows=[];joints=[];parts=[];index={};actions={};vectors={}
    for tag in ('439','677'):
        z=load(tag,meta)
        start=meta['snapshots'][tag]['clock']
        for h,arm in enumerate(meta['order']):
            mark=meta['arms'][tag+'-'+arm]
            entry=mark['entry'];fork=mark['fork']
            R=rotation(z['q'][h,:,3:7].astype(float))
            tilt=R[:,2,2]>=np.cos(np.deg2rad(5))
            near=np.flatnonzero(tilt[:-1]&tilt[1:]&(np.arange(1,len(tilt))+start>entry))[0]
            yaw=np.einsum('ij,ij->i',R[:,2,:],z['v'][h,:,3:6])
            j=np.flatnonzero((yaw[:-1]>=0)&(yaw[1:]<0)&(np.arange(1,len(yaw))>=near))[0]+1
            zero=j+start
            fields,total=components(z,h)
            assert zero-6>=fork and zero+14<fork+24
            for rel in range(-6,15):
                k=zero+rel;i=j+rel;b=k-fork
                s=slice(b*5,b*5+5)
                assert np.all(z['ticks'][h,s]==k)
                item=dict(tag=tag,arm=arm,zero=zero,rel=rel,k=k)
                row=dict(**item,wz=yaw[i],wz_next=yaw[i+1],total=total[s].mean())
                for foot,d in fields.items():
                    p=d['p'][s];f=d['f'][s];live=d['load'][s]>0
                    row[foot]=d['torque'][s].mean()
                    xy_rows.append(dict(**item,foot=foot,contact_solves=int(sum(live)),normal_N=d['load'][s].mean(),
                        forward_mm=p[:,0].mean() if live.all() else '',left_mm=p[:,1].mean() if live.all() else '',
                        forward_N=f[:,0].mean(),left_N=f[:,1].mean(),moment=row[foot]))
                    vectors[tag,h,rel,foot]=(p,f,d['couple'][s],d['torque'][s],live)
                step_rows.append(row);index[tag,h,rel]=row
                actions[tag,h,rel]=np.stack([z['received'][h,i],z['q'][h,i,7:],z['v'][h,i,6:]]).astype(float)
    for rel in range(-6,15):
        for h,arm in enumerate(meta['order']):
            for foot in ['left','right']:
                p,f,c,t,l=vectors['439',h,rel,foot];q,g,d,u,m=vectors['677',h,rel,foot]
                known=l&m
                difference=(t-u).mean()
                vals=['']*3
                if known.all():
                    vals=[cross((p+q)/2,f-g).mean(),cross(p-q,(f+g)/2).mean(),(c-d).mean()]
                    np.testing.assert_allclose(sum(vals),difference,atol=1.e-7)
                parts.append(dict(rel=rel,arm=arm,foot=foot,k439=index['439',h,rel]['k'],k677=index['677',h,rel]['k'],
                    valid=int(known.sum()),force=vals[0],lever=vals[1],couple=vals[2],delta=difference))
        a,b=[np.stack([actions[tag,h,rel] for h in range(4)]) for tag in ['439','677']]
        for j,kind in enumerate(['command','angle','rate']):
            for n,name in enumerate(names):
                x=a[:,j,n];y=b[:,j,n]
                gap=max(x.min()-y.max(),0)-max(y.min()-x.max(),0)
                joints.append(dict(rel=rel,field=kind,joint=name,low439=x.min(),high439=x.max(),low677=y.min(),high677=y.max(),gap=gap))
    screened=[]
    assert names[12]=='right_knee'
    for tag in meta['snapshots']:
        z=load(tag,meta);start=meta['snapshots'][tag]['clock']
        for h,arm in enumerate(meta['order']):
            rec=meta['arms'][tag+'-'+arm]
            assert rec['fork']==rec['entry']+9
            for threshold in (1.5,2.,2.5):
                # Only current pre-action policy feedback and the nominal rate-limited target are available.
                # True instantaneous qvel is logged for comparison but cannot trigger the change.
                pos=rec['fork']-start+1
                row=slice(pos,pos+20)
                reverse=z['received'][h,row,12]-z['prev'][h,row,12]<=-.04+2e-6
                speed=z['obs'][h,row,32]
                idx=np.flatnonzero(reverse&(speed>threshold))
                col=pos+int(idx[0]) if len(idx) else None
                screened.append(dict(tag=tag,arm=arm,threshold=threshold,first=start+col if col else '',
                    age=start+col-rec['entry'] if col else '',hits=len(idx),
                    feedback=z['obs'][h,col,32] if col else '',truth=z['v'][h,col,18] if col else '',
                    target=z['received'][h,col,12] if col else '',previous=z['prev'][h,col,12] if col else ''))
    check(out/'screen.csv',screened)
    for name,data in [('turn',step_rows),('feet',xy_rows),('terms',parts),('joints',joints)]:check(out/(name+'.csv'),data)
    print('Verified',len(step_rows),'control steps,',len(parts),'foot comparisons and',len(joints),'joint ranges')
if __name__=='__main__':main()
