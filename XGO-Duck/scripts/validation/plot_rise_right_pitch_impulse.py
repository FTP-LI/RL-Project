"""Trace the 4 ms transition with actual contact locations and tangential forces."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
out=Path(__file__).resolve().parents[2]/'records/reports/rise-right-pitch-impulse'
font='/mnt/c/Windows/Fonts/msyh.ttc'
fontManager.addfont(font);mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
with np.load(out/'solver.npz') as src:z=dict(src)
keys=list(z['keys']);f=z['contacts'].astype(float)
rel=f[...,1:4]-z['center'][:,:-1,None,:]
M=np.cross(rel,f[...,4:7])[...,2]+f[...,9]
T=np.stack([(M*(f[...,0]==g)).sum(-1) for g in [2,3]],axis=-1)
J=np.pad(np.cumsum(T*4,axis=1),((0,0),(1,0),(0,0)))
t=np.arange(51)*4
fig=plt.figure(figsize=(12.8,8.5),facecolor='white')
grid=fig.add_gridspec(3,4,height_ratios=[1,1.05,1.65],top=.895,bottom=.137,left=.078,right=.977,hspace=.75,wspace=.55)
fig.text(.077,.95,'297号  |  右脚有载荷时，接触点相距多远？',fontsize=19,color='#113553',weight='bold')
navy='#154968';orange='#c24a19';green='#0b826c'
for col,(tag,title) in enumerate([('p1-s1','第1次早触发'),('p2-s2','第2次晚触发')]):
    pick=[45,36][col];ms=pick*4
    a,b,c=[keys.index(tag+'-'+arm) for arm in ('a','b','minus')]
    delta=J[c]-(J[a]+J[b])/2
    ax=fig.add_subplot(grid[0,col*2:col*2+2])
    for values,color,name in [(delta[:,0],green,'左脚'),(delta[:,1],orange,'右脚'),(delta.sum(1),navy,'合计')]:
        ax.plot(t,values,label=name,color=color,lw=2)
    ax.axhline(0,c='#ccc',lw=.8);ax.axvline(60,c='#777',ls=':',lw=1)
    ax.axvspan(ms,ms+4,color='#ffc36b',alpha=.45)
    ax.set(xlim=(0,200),ylim=(-.89,.52),ylabel='角冲量差(mN·m·s)')
    ax.set_title(title+'  /  '+tag+f'   高亮时刻{ms}ms',loc='left',color=navy)
    ax.legend(ncol=3,loc='lower left',frameon=False,fontsize=9)
    ax=fig.add_subplot(grid[1,col*2:col*2+2])
    for i,color,mark,name in [(a,navy,'o','对照A'),(b,green,'+','对照B'),(c,orange,'x','右髋调整')]:
        spans=[]
        for j in range(pick-5,pick+5):
            xy=rel[i,j,f[i,j,:,0]==3,:2]*1000
            spans.append(np.linalg.norm(xy[:,None]-xy[None,:],axis=-1).max(initial=0))
        ax.plot(t[pick-5:pick+5],spans,marker=mark,ms=7,color=color,lw=1.6,label=name)
    ax.axvspan(ms,ms+4,color='#ffc36b',alpha=.45)
    ax.set(xlim=(ms-21,ms+17),xticks=t[pick-5:pick+5:2],ylim=(-4,80),yticks=[0,25,50],ylabel='接触点最大间距(mm)',xlabel='触发后时间(ms)')
    ax.legend(ncol=3,loc='upper center',frameon=False,fontsize=9)
    for jj,i in enumerate([a,c]):
        ax=fig.add_subplot(grid[2,col*2+jj])
        u=f[i,pick,f[i,pick,:,0]==3]
        xy=(u[:,1:3]-z['center'][i,pick,:2])*1000
        color=[navy,orange][jj]
        ax.scatter(*xy.T,s=u[:,6]*65,alpha=.45,c=color)
        ax.quiver(*xy.T,u[:,4],u[:,5],angles='xy',scale_units='xy',scale=.1,color=color,width=.009)
        ax.set_title(('对照A' if jj==0 else '右髋调整')+'   %.2fN'%u[:,6].sum(),loc='left',fontsize=11,color=color)
        ax.set(xlim=(-90,-20),ylim=(-37,33),xticks=[-80,-60,-40],yticks=[-30,-10,10,30],xlabel='相对质心X(mm)')
        if jj==0:ax.set_ylabel('相对质心Y(mm)')
        ax.grid(alpha=.16);ax.set_aspect('equal')
fig.text(.078,.029,'上图从触发时刻累加右髋调整组相对两遍对照均值的差。下图取高亮起点，圆面积表示竖直载荷，箭头表示水平力（每10mm代表1N）。',fontsize=11,color=navy)
fig.savefig(out/'impulse.png',dpi=125)
