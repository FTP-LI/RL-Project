"""Align standing targets at each actual entry and compare raw requests, issued values and joint positions."""
from pathlib import Path
import csv,numpy as np,sys
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-pitch-only'
def read(f):
    with (out/f).open() as stream:return list(csv.DictReader(stream))
with np.load(out/'handoff-traces.npz') as z:
    tr=dict(z)
with np.load(out/'blend.npz') as z:p=z['pack']
details=read('gate.csv')
index={(r['role'],int(r['world']),int(r['k'])):i for i,r in enumerate(details)}
cases=read('timing.csv')
curves=[];paths=[]
for arm in cases:
    if not arm['entry']:continue
    role=arm['role'];w=int(arm['world']);entry=int(arm['entry'])
    i=tr['roles'].tolist().index(role);j=tr['worlds'].tolist().index(w)
    group=[]
    for off in range(25):
        k=entry+off;pos=index[role,w,k]
        packet=p[pos]
        q=tr['q'][i,k-342,j];v=tr['v'][i,k-342,j]
        actual=float(q[9]);sent=float(packet[2,2]);request=float(packet[7,2])
        assert abs(sent-tr['u'][i,k-342,j,2])<2e-5
        row=dict(role=role,world=w,step=k,offset=off,request=request,sent=sent,angle=actual,
            gap=abs(request-sent),tracking=abs(actual-sent),speed=float(np.linalg.norm(v[3:6])),
            head=float(details[pos]['head']),left=float(details[pos]['left']),right=float(details[pos]['right']))
        curves.append(row);group.append(row)
    paths.append(dict(role=role,world=w,entry=entry,mean_request_gap=float(np.mean([r['gap'] for r in group])),
        mean_tracking_gap=float(np.mean([r['tracking'] for r in group])),max_speed=max(r['speed'] for r in group),
        passed=int(arm['passed'])))
def save(file,rows):
    f=out/file
    if '--write' in sys.argv:
        with f.open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    prev=read(file)
    assert len(prev)==len(rows)
    for a,b in zip(prev,rows):
        for key,x in b.items():
            if isinstance(x,str):assert a[key]==x
            else:assert abs(float(a[key])-x)<1.e-7
save('pitch.csv',curves);save('paths.csv',paths)
assert len(curves)==25*len(paths)
print('Verified',len(curves),'measurements and',len(paths),'handoffs')
if '--plot' in sys.argv:
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt,font_manager as fm
    font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
    if font.exists():fm.fontManager.addfont(str(font))
    matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
    matplotlib.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(3,3,figsize=(12.4,7.8),layout='constrained')
    fig.suptitle('交接后的左髋俯仰',fontsize=16,weight='bold',color='#213748')
    for j,w in enumerate([297,439,677]):
        for n,(field,title) in enumerate([('request','模型请求'),('sent','已下发目标'),('angle','实测角度')]):
            ax=axes[n,j]
            for role,color,label,ls in zip(tr['roles'],['#356DA0','#DF7C2E','#02806E'],['原控制甲','原控制乙','单髋输出'],['--',':','-']):
                take=[r for r in curves if r['role']==role and r['world']==w]
                ax.plot([r['offset'] for r in take],[r[field] for r in take],lw=2,color=color,label=label,ls=ls)
            if n==0:ax.set_title(str(w)+'号')
            if n==2:ax.set_xlabel('交接后拍数')
            if j==0:ax.set_ylabel(title+'（rad）')
            ax.set_xlim(0,24);ax.set_xticks(range(0,25,4))
            ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.17)
    axes[0,0].legend(fontsize=8,ncol=3,frameon=False)
    fig.savefig(out/'pitch.png',dpi=112)

# Compare on the same candidate inputs, not across two independently simulated bodies.
coupling=[]
with np.load(out/'blend.npz') as z:names=z['names'].tolist();bounds=z['limits']
for arm in cases:
    if not arm['entry'] or arm['role']!='pitch-only':continue
    w=int(arm['world']);entry=int(arm['entry'])
    idx=[index[arm['role'],w,entry+t] for t in range(1,25)]
    a=p[idx].astype(float)
    d=a[:,2]-a[:,3];r=a[:,7]-a[:,5]
    peak,axis=np.unravel_index(np.argmax(np.abs(d)),d.shape)
    # Verify the requested and actual changes for hip pitch and knee at the first
    # altered input using the unaltered mixing ratio and the recorded saturation.
    assert np.array_equal(a[:,6],a[:,4])
    for j in [2,3]:
        val=a[0,6,j]
        prev=a[0,0,j]
        low,high=bounds[j]
        def mix(model):return prev+np.clip(np.clip(val+2/25*(model-val),low,high)-prev,-.04,.04)
        assert abs(mix(a[0,7,j])-mix(a[0,5,j])-d[0,j])<1e-6
    coupling.append(dict(world=w,entry=entry,first=entry+1,hip_request_change=r[0,2],knee_request_change=r[0,3],
        hip_target_change=d[0,2],knee_target_change=d[0,3],first_main=names[abs(d[0]).argmax()] if abs(d[0]).max()>2e-5 else 'none',
        changed_steps=int((abs(d).max(1)>2e-5).sum()),peak_step=entry+int(peak)+1,
        peak_joint=names[axis],peak_change=d[peak,axis]))
save('coupling.csv',coupling)
print('Same-input effects',len(coupling),'paths',sum(row['changed_steps'] for row in coupling),'packets')
