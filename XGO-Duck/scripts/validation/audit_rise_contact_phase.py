"""Compare readings only until controllers actually hand over. No resimulation."""
import io,csv,sys
from geometry_rise_contact_phase import data,keys,ref,states,reconstruct,np,cfg,out
H,L,R=reconstruct()
def emit(name,rows):
    buf=io.StringIO();w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader()
    for r in rows:w.writerow({k:round(float(x),9) if isinstance(x,(float,np.floating)) else x for k,x in r.items()})
    f=out/(name+'.csv')
    if '--write' in sys.argv:f.write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8')==buf.getvalue()
angles=[];window=[];diff=[];feet=[];total=[];excerpts=[];comparisons=[]
parts=['head','left','right']
for i,key in enumerate(keys):
    tag,arm=key.split('-',1);z=data[tag];snap=ref['snapshots'][tag];j=snap['order'].index(arm)
    stem=dict(tag=tag,arm=arm)
    start=snap['clock'];ticks=z['ticks'][j];sub=z['sub'][j]
    loads=sub[:,47:50];sample=ticks[4::5]+1-start
    for p,P in enumerate((H,L,R)):
        flags=z['head'][j,sample] if not p else z['feet'][j,sample,p-1]
        observed=z['loads'][j,sample,p]>0
        solved=loads[4::5,p]>0
        total.append(dict(**stem,part=parts[p],samples=len(sample),all_solves=len(sub),
            sign_miss=int(((loads[:,p]>0)!=(P[i,:,0,0]<0)).sum()),flag_solve=int((flags!=solved).sum()),
            flag_recomputed=int((flags!=observed).sum()),changed=int((observed!=solved).sum())))
        for n,k in enumerate(ticks[4::5]+1):
            if flags[n]!=solved[n] or observed[n]!=solved[n] or (tag=='297' and p==1 and 410<=k<=416):
                f=n*5+4
                feet.append(dict(**stem,part=parts[p],k=k,flag=int(flags[n]),last_bw=loads[f,p],next_bw=z['loads'][j,sample[n],p],
                    before_um=P[i,f,0,0]*1e6,after_um=P[i,f,1,0]*1e6))
    for n in range(50):
        pre=H[i,n,0];post=H[i,n,1]
        window.append(dict(**stem,k=ticks[n],end_ms=4*(n+1),head_bw=loads[n,0],left_bw=loads[n,1],right_bw=loads[n,2],
              before_um=pre[0]*1e6,after_um=post[0]*1e6,vertex=int(pre[-1]),
              end_mm_s=post[1]*1000,base_mm_s=post[2]*1000,rotation_mm_s=post[3]*1000,
              neck_mm_s=post[4]*1000,head_mm_s=post[5:8].sum()*1000,
              left_knee_mm_s=L[i,n,1,7]*1000,left_ankle_mm_s=L[i,n,1,8]*1000))
    if tag=='297':
        for n in range(50,len(sub)):
            x=L[i,n,0];y=L[i,n,1]
            excerpts.append(dict(**stem,k=ticks[n],ms_end=4*(1+n%5),before_um=x[0]*1e6,after_um=y[0]*1e6,
                left_bw=loads[n,1],start_mm_s=x[1]*1000,end_mm_s=y[1]*1000,base_mm_s=x[2]*1000,spin_mm_s=x[3]*1000,
                hip_mm_s=x[4:7].sum()*1000,knee_mm_s=x[7]*1000,ankle_mm_s=x[8]*1000))
    angles.append(dict(**stem,k=start,v0=z['v'][j,0,9],knee_delta=z['received'][j,0,3]-z['prev'][j,0,3],
        knee20=L[i,4,1,7]*1000,ankle20=L[i,4,1,8]*1000,foot20=L[i,4,1,1]*1000,
        rotation20=H[i,4,1,3]*1000,head20=H[i,4,1,1]*1000,entry=ref['arms'][key]['entry']))
for t in ('677','297','439'):
    snap=ref['snapshots'][t];z=data[t]
    for u,v in [('alternate-a','alternate-b'),('legacy-a','legacy-b'),('alternate-a','legacy-a'),('alternate-b','legacy-b'),
                ('alternate-a','legacy-b'),('alternate-b','legacy-a'),('original-a','original-b')]:
        i,j=[snap['order'].index(x) for x in (u,v)]
        a,b=[keys.index(t+'-'+x) for x in (u,v)]
        # End this comparison before a different policy branch can send its first command.
        stop=min([ref['arms'][t+'-'+x]['entry']-snap['clock'] for x in (u,v)]+[10])
        if u.startswith('original'):stop=10
        count=5*stop
        assert count>0
        sa,sb=z['sub'][[i,j],:count]
        assert np.array_equal(sa[0,:41],sb[0,:41])
        cmd=np.max(abs(z['received'][i,:stop]-z['received'][j,:stop]),axis=1)
        qv=states[[a,b],:count,1]
        vel=abs(qv[0,:,21:]-qv[1,:,21:])
        tests=dict(command=(cmd,cfg['command']),left=(abs(sa[:,48]-sb[:,48]),cfg['force']),
             right=(abs(sa[:,49]-sb[:,49]),cfg['force']),head=(abs(sa[:,47]-sb[:,47]),cfg['force']),
             torso=(vel[:,3:6].max(1),cfg['angular']),neck=(vel[:,11],cfg['angular']),pitch=(vel[:,12],cfg['angular']))
        def first(x,limit,action=False):
            at=np.flatnonzero(x>limit)
            if not len(at):return ''
            return int(at[0])*20 if action else 4*(1+int(at[0]))
        for scale in [0]+cfg['scales']:
            diff.append(dict(tag=t,one=u,two=v,until_ms=4*count,scale=scale,
                **{name:first(x,scale*lim,name=='command') for name,(x,lim) in tests.items()},
                head_on_off=first((sa[:,47]>0)!=(sb[:,47]>0),0)))
        for n in range(count):
            x,y=H[a,n,1],H[b,n,1]
            comparisons.append(dict(tag=t,one=u,two=v,end_ms=4*(n+1),cmd=cmd[n//5],head=sa[n,47]-sb[n,47],
                left=sa[n,48]-sb[n,48],right=sa[n,49]-sb[n,49],height_um=(x[0]-y[0])*1e6,
                vz_mm_s=(x[1]-y[1])*1e3,base_mm_s=(x[2]-y[2])*1e3,rotation_mm_s=(x[3]-y[3])*1e3,
                neck_mm_s=(x[4]-y[4])*1e3,head_mm_s=(x[5:8]-y[5:8]).sum()*1e3))
for name,rows in [('initial',angles),('onsets',diff),('changes',comparisons),('head',window),('left',excerpts),('timing',feet),('agreement',total)]:emit(name,rows)
for p in parts:
    print(p,{name:sum(int(r[name]) for r in total if r['part']==p) for name in ('samples','all_solves','sign_miss','flag_solve','flag_recomputed','changed')})
print('Verified',len(angles),'trajectories and',len(diff),'onset comparisons.')
