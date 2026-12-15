"""Plot observed solver and controller readings in distinct layers."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-head-onset-677'
def rows(n):
    with (out/(n+'.csv')).open() as f:return list(csv.DictReader(f))
blue='#125985';red='#c24c24';green='#00836a';grey='#657383'
def vals(data,name):return np.array([float(r[name]) for r in data])
sol=rows('solves677');observed=rows('controls677')
fig,axes=plt.subplots(3,1,figsize=(10.3,8.6),sharex=True,layout='constrained')
for i,(key,col) in enumerate([('ankle-a',blue),('ankle-b',red)]):
    v=[r for r in sol if r['role']==key and int(r['ms'])<=84]
    c=[r for r in observed if r['role']==key and int(r['ms'])<=80]
    ms=vals(v,'ms')
    kw=dict(color=col,ls='--' if i else '-',marker='o' if i else 's',lw=1.9,ms=4.5,alpha=.93,label=['固定指令甲','固定指令乙'][i])
    axes[0].plot(ms,vals(v,'head_bw')*100,**kw)
    axes[0].scatter(vals(c,'ms'),vals(c,'head_bw')*100,marker='D',s=76,facecolors='none',edgecolors=col,lw=1.8,zorder=4)
    axes[1].plot(ms,vals(v,'left_N'),**kw)
    axes[2].plot(ms,vals(v,'rate_after'),**kw)
for n,(ax,title) in enumerate(zip(axes,['头部载荷（体重百分比）','左脚法向力（N）','右踝实测转速（rad/s）'])):
    ax.grid(axis='y',color='#e1e8ed');ax.set_ylabel(title)
    ax.axvspan(24,28,color=green,alpha=.10)
    for t in [20,40,60,80]:ax.axvline(t,color=grey,ls=':',lw=1.2)
    ax.set_xlim(-1,85);ax.set_xticks([0,8,16,20,24,28,36,40,48,56,60,64,68,76,80,84])
axes[0].set_ylim(-1.8,21)
axes[0].text(1,18,'折线为求解结束值，空心菱形为控制器刷新后的读数',color=grey,fontsize=10)
axes[1].legend(ncol=2,frameon=False,loc='lower left')
axes[2].set_xlabel('距第347步起点的时间（ms） · 60ms处进入第350步')
fig.suptitle('677号 · 相同指令下的两次接触过程',fontsize=16)
fig.savefig(out/'onset.png',dpi=130)
with np.load(out.parent/'rise-knee-brake-probe/439.npz') as z:
    fig,axes=plt.subplots(2,3,figsize=(11,7.1),layout='constrained',sharex=True,sharey=True)
    for i,h in enumerate([0,1]):
        for j,t in enumerate([14,15,16]):
            ax=axes[i,j]
            c=z['contacts'][h,t];c=c[c[:,0]==2]
            p=(c[:,1:3]-z['sub'][h,t,:2])*1000
            center=np.average(p,axis=0,weights=c[:,6])
            ax.scatter(*p.T,s=c[:,6]*165,c=[blue,red][i],alpha=.58,edgecolor='white')
            ax.quiver(*p.T,*c[:,4:6].T,color='#233847',angles='xy',scale_units='xy',scale=.063,width=.009)
            ax.scatter(*center,marker='x',s=78,color='black',lw=2)
            ax.set_xlim(0,97);ax.set_ylim(-33,41);ax.grid(alpha=.21);ax.set_aspect('equal')
            if i==0:ax.set_title(f'第{(t//5)+367}步 · {(t+1)*4}ms')
            if i==1:ax.set_xlabel('世界X方向（mm）')
            if j==0:ax.set_ylabel(['右膝原样甲','右膝下调减半甲'][i]+' · 世界Y方向（mm）')
    fig.suptitle('439号左脚 · 圆面积表示法向力，箭头表示水平力，叉号表示压力中心',fontsize=14)
    fig.savefig(out/'support.png',dpi=135)
