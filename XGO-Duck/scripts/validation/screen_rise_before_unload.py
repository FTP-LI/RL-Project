"""Count first feasible interventions. A missing sensor can bound, not certify, an opportunity."""
from analyze_rise_before_unload import *
def fmt(a):return ' '.join(map(str,sorted(a)))
def main():
    z=dataset()
    c=cfg['screen'];assert c['cap']==1.08 and c['stop_age']==20
    fixed=set(c['fixed']);cases=[];pairs=[];peaks=[]
    previous=list(rows(prior/'archive-pairs.csv'))
    for i,(source,role) in enumerate(runs):
        if i%2==0:
            lost=fixed.copy();known=fixed.copy();possible=fixed.copy()
        m=read(out/'sources.json')['inputs'][i]
        a=arrays(out.parent/source/'conditions.npz',m['flags'])
        stable=(a['flags'][a['arms'].tolist().index(role),-150:]==0).sum(0)
        lost&=set(np.flatnonzero(stable<150))
        sure=set();maybe=set()
        for j,w in enumerate(ids):
            e,v=signals(z,i,w)
            p=v['left_ankle_previous'];u=v['left_ankle_target'];h=z['head'][i,:,j]
            t=(step>=e)&(step<=e+c['stop_age'])&(e>=0)
            assert e<0 or t.sum()==21
            cut=np.minimum(u,np.maximum(p,c['cap']))
            moves=t&(u-cut>2e-5)
            l=v['left'];r=v['right'];feet=np.minimum(l,r)
            yes=moves&(feet>=.1)&(h==0)
            could=moves&((feet>=.1)|np.isnan(feet))&(h!=1)
            assert np.all(~yes|could)
            if yes.any():sure.add(w)
            if could.any():maybe.add(w)
            def hit(a):return int(step[a][0]) if a.any() else ''
            peak=int(np.argmax(np.where(t,u,-np.inf))) if t.any() else None
            cases.append(dict(source=source,role=role,world=w,entry=e,stable=stable[w],peak=u[peak] if t.any() else '',
                peak_step=step[peak] if t.any() else '',load_available=int(np.isfinite(l).all()),head_available=int((h>=0).all()),
                raw=hit(moves),possible=hit(could),known=hit(yes),first_target=u[yes][0] if yes.any() else '',
                first_cap=cut[yes][0] if yes.any() else ''))
            if w==677 and i in [8,32,33]:
                peaks.append(dict(path={8:'reference',32:'A',33:'B'}[i],k=step[peak],age=step[peak]-e,
                     peak=u[peak],actual_at_peak=v['left_ankle_angle'][peak],first=hit(yes),
                     angle_max=v['left_ankle_angle'][t].max(),age_max=step[t][v['left_ankle_angle'][t].argmax()]-e))
        known&=sure;possible&=maybe
        if i%2==1:
            if i<30:assert previous[i//2]['missed']==fmt(lost)
            pairs.append(dict(source=source,arm='original' if i<32 else 'previous_probe',
                common_missed=fmt(lost),known=fmt(lost&known),possible=fmt(lost&possible),
                known_count=len(lost&known),max_count=len(lost&possible)))
    for name,t in [('cases',cases),('pairs',pairs),('peaks',peaks)]:common.emit(name,t)
    assert len(cases)==340 and np.ceil(peaks[0]['peak']*100)/100==c['cap']
    for w in [None,*ids]:
        a=[t for t in cases[:300] if w is None or w==t['world']]
        print(w,len(a),sum(t['stable']==150 for t in a),*[sum(bool(t[k]) and (not passed or t['stable']==150) for t in a)
              for k in ['raw','possible','known'] for passed in (False,True)])
    print('pairs with two known / upper bound',*[sum(r[k]>=2 for r in pairs[:15]) for k in ('known_count','max_count')])
if __name__=='__main__':main()
