"""Interpret the preceding five physics solves independently from the current protection flag."""
from compare_rise_knee_feedback import *
def probe(t,z,meta):
    rows=[];pre=[];summary=[]
    start=meta['snapshots'][t]['clock']
    i,j=1,2
    arms=meta['order'];assert arms[i:j+1]==['alternate-a','alternate-b']
    zero=min(meta['arms'][t+'-'+x]['entry'] for x in arms[i:j+1])
    assert zero<=start+9
    np.testing.assert_array_equal(z['ticks'][i],z['ticks'][j])
    ticks=z['ticks'][i];a,b=z['sub'][i],z['sub'][j]
    for index in [i,j]:
        entry=meta['arms'][t+'-'+arms[index]]['entry']
        for k in range(start,min(entry+1,start+10)):
            n=k-start
            p=z['prev'][index,n];o=z['obs'][index,n];l=z['loads'][index,n]
            s=z['sub'][index,n*5:(n+1)*5]
            prior=z['sub'][index,5*n-1,47:50] if n else None
            np.testing.assert_allclose(s[0,:21],z['q'][index,n],atol=1e-7)
            rows.append(dict(tag=t,arm=arms[index],step=k,offset_ms=(k-zero)*20,entry=entry,
                head=int(z['head'][index,n]),head_bw=l[0],prior_head_bw=prior[0] if n else '',
                left=l[1],right=l[2],prior_left=prior[1] if n else '',prior_right=prior[2] if n else '',
                target=np.rad2deg(np.abs(p[[3,12]].astype(float)).mean()),
                sensor=np.rad2deg(np.abs(o[[9,18]].astype(float)+home[[3,12]]).mean())))
        for jj,k in enumerate(ticks[:5*(zero-start)]):
            u=z['sub'][index,jj]
            pre.append(dict(tag=t,arm=arms[index],step=int(k),ms=int((k-zero)*20+(jj%5)*4),
                       head_bw=u[47],left_bw=u[48],right_bw=u[49],yaw_rate=u[26],
                       neck=u[12],neck_rate=u[32],pitch_rate=u[25]))
    last=zero-start
    def first(mask,dt):
        idx=np.flatnonzero(mask)
        return int(idx[0]*dt-20*last) if len(idx) else ''
    def first_ctrl(name,eps):
        gap=np.abs(z[name][i,:last+1].astype(float)-z[name][j,:last+1].astype(float))
        return first(gap.reshape(last+1,-1).max(1)>eps,20)
    end=5*last
    summary.append(dict(tag=t,earliest=zero,
            received_ms=first_ctrl('received',2e-5),head_flag_ms=first_ctrl('head',0),
            prior_force_ms=first((a[:end,47]>0)!=(b[:end,47]>0),4),
            head_gap_5pct_ms=first(np.abs(a[:end,47]-b[:end,47])>.05,4),
            foot_gap_5pct_ms=first(np.max(abs(a[:end,48:50]-b[:end,48:50]),axis=1)>.05,4),
            rate_gap_ms=first(np.linalg.norm(a[:end,24:27]-b[:end,24:27],axis=1)>.05,4)))
    return rows,pre,summary
if __name__=='__main__':
    meta=json.loads((out/'receipt.json').read_bytes())
    tables=[[],[],[]]
    for t in ['297','677','439','465']:
        for a,b in zip(tables,probe(t,load(out,meta,t),meta)):a.extend(b)
    for name,records in zip(['handoff','precontact','first-gap'],tables):emit(name,records)
    print('Verified',len(tables[0]),'admission packets and',len(tables[1]),'prior solver samples')
