"""Describe the five passing alerts. No threshold is fitted from them."""
from analyze_rise_early_spin import *
def main():
    trace=[]
    def sample(source,arm,w,entry,hit,stable,start,o,q,v,load,prev,goal):
        for k in range(hit-5,402):
            n=k-start;g=-o[n,3:6];speed=norm(o[n,:3]);spin=g.dot(o[n,:3])/norm(g)
            trace.append(dict(source=source,arm=arm,world=w,entry=entry,hit=hit,stable=stable,k=k,
                elapsed_ms=20*(k-hit),age=k-entry,observed=speed,actual=norm(v[n,3:6]),spin=spin,
                pitch=o[n,1],tilt=np.degrees(np.arccos(np.clip(g[2]/norm(g),-1,1))),
                true_tilt=np.degrees(np.arccos(np.clip(1-2*q[n,4:6].dot(q[n,4:6]),-1,1))),
                left=load[n,1],right=load[n,2],head=load[n,0],
                left_yaw_prev=prev[n,0],right_yaw_prev=prev[n,9],left_yaw=goal[n,0],right_yaw=goal[n,9],
                left_actual=q[n,7],right_actual=q[n,16]))
    ref=read(out/'sources.json');z=arrays(out/'batch.npz',ref['hash'])
    for r in rows(out/'alerts.csv'):
        if not r['hit'] or not r['role'].startswith('phase-'):continue
        i=ref['order'].index(r['role']);w=int(r['world']);j=z['worlds'][i].tolist().index(w)
        load=np.array([[t['head_bw'],t['left_bw'],t['right_bw']] for t in rows(batch/'loads.csv')
                 if t['role']==r['role'] and t['world']==r['world']],float)
        sample(batch.name,r['role'],w,int(r['entry']),int(r['hit']),int(r['stable']),330,
          *(z[key][i,:,j].astype(float) for key in ['obs','qpos','qvel']),load,
          *(z[key][i,:,j].astype(float) for key in ['prev','target']))
    for r in rows(out/'replays.csv'):
        if not r['hit'] or r['stable']!='150':continue
        folder=out.parent/r['source'];m=read(folder/'receipt.json')
        tag=r['arm'].rsplit('-',2)[0];j=m['snapshots'][tag].get('order',m['order']).index(r['arm'][len(tag)+1:])
        z=arrays(folder/(tag+'.npz'),m['traces'][tag])
        sample(folder.name,r['arm'],int(r['world']),int(r['entry']),int(r['hit']),int(r['stable']),int(r['first']),
          *(z[key][j].astype(float) for key in ['obs','q','v','loads','prev','target']))
    assert len([r for r in trace if r['elapsed_ms']==0])==10
    for r in trace:
        if r['elapsed_ms']==0:assert r['observed']>2
        if r['elapsed_ms']==-20:assert r['observed']>1
        if r['k']==401 and r['stable']==150:assert r['actual']<=1 and r['true_tilt']<=15
    common.emit('pairs',trace)
    print('Compared',sum(t['elapsed_ms']==0 for t in trace),'alerts through step 401')
if __name__=='__main__':main()
