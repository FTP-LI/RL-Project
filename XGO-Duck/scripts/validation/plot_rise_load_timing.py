"""Distinguish programmed waiting from the logged handoff."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-load-timing'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
steps=read('motion.csv')
summary=read('summary.csv')
groups=[('original','立即接手','#1e5493'),('legacy','最少1拍','#128376'),('alternate','最少3拍','#c94828')]
fig,axes=plt.subplots(3,3,figsize=(13.6,9))
fig.patch.set_facecolor('#f9fbfd')
for i,tag in enumerate(['439','677','297']):
    for j,(key,title) in enumerate([('velocity','右膝角速度（rad/s）'),('right','右脚载荷占体重比例'),('elevation','前向轴仰角（°）')]):
        ax=axes[i,j]
        for role,name,color in groups:
            for n,a in enumerate('ab'):
                rows=[r for r in steps if r['tag']==tag and r['arm']==role+'-'+a and int(r['age'])<=(65 if j==2 else 12)]
                xs=[int(r['age']) for r in rows];ys=[float(r[key]) for r in rows]
                ax.plot(xs,ys,color=color,lw=1.7,ls='--' if n else '-',label=name+'甲乙'[n])
                t=int(rows[0]['entry'])-int(rows[0]['k'])
                if t<len(rows):ax.scatter(t,ys[t],marker='o' if not n else 'x',s=28,c=color,zorder=4)
        ax.grid(alpha=.2);ax.set_title(tag+'号 · '+title)
        if i==2:ax.set_xlabel('首次允许后的拍数（每拍20ms）')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=6,frameon=False)
fig.tight_layout(rect=(.01,.01,.99,.94))
fig.savefig(out/'comparison.png',dpi=135)
plt.close(fig)
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
palette=['#dae5f1','#533c83','#bb644c','#068575','#c0ebd9','#d2403f','#ddd6ba']
labels=['仍在等待','观测倾角','头部接触','交接首拍','合格','失分','其他条件']
fig,axes=plt.subplots(1,2,figsize=(14,9),gridspec_kw={'width_ratios':[1,1.65]})
series=[];scores=[];names=[];ticks=[];counts=[]
for tag in ['439','677','297','223','465']:
    for role,title,_ in groups:
        for a,trial in zip('ab','甲乙'):
            rows=[r for r in steps if r['tag']==tag and r['arm']==role+'-'+a]
            if not rows:continue
            wait=next(v['wait'] for v in summary if v['tag']==tag and v['arm']==role+'-'+a)
            entry=int(rows[0]['entry'])
            states=[]
            for r in rows[:13]:
                k=int(r['k']);blocked=r['blocked'].split()
                states.append(3 if k==entry else 4 if k>entry else 0 if int(r['age'])<int(wait) else 2 if 'head' in blocked else 1 if 'angle' in blocked else 6)
            series.append(states)
            scores.append([4 if r['good']=='1' else 5 for r in rows[-150:]])
            names.append(tag+'号 · '+('未触发' if role=='alternate' and wait=='0' else title)+trial)
            ticks.append(entry);counts.append(scores[-1].count(4))
for j,mat in enumerate((series,scores)):
    ax=axes[j];ax.imshow(mat,cmap=ListedColormap(palette),vmin=0,vmax=6,interpolation='nearest',aspect='auto')
    ax.set_yticks(range(len(names)),names if j==0 else [])
    ax.set_title('首次允许后的交接过程' if not j else '第401至550步的逐拍评分',pad=12)
    if not j:
        ax.set_xticks(range(13))
        ax.set_xlabel('距首次允许的拍数（格内数字为接手步号）')
        for i,x in enumerate(series):ax.text(x.index(3),i,str(ticks[i]),ha='center',va='center',color='white',fontsize=9)
    else:
        xs=[0,24,49,74,99,124,149];ax.set_xticks(xs,[x+401 for x in xs])
        ax.set_xlabel('步号（右侧为合格拍数）')
        for i,c in enumerate(counts):ax.text(151,i,str(c),va='center',ha='left',fontsize=10)
    for i in range(len(names)-1):
        ax.axhline(i+.5,color='white',lw=2.6 if names[i][:3]!=names[i+1][:3] else .65)
labels[4]='接手后／评分合格'
fig.legend(handles=[Patch(color=c,label=t) for c,t in zip(palette,labels) if c in [palette[v] for v in np.unique(series)]+palette[4:6]],loc='upper center',ncol=7,frameon=False)
fig.tight_layout(rect=(0,0,.97,.945))
fig.savefig(out/'windows.png',dpi=148)
plt.close(fig)
rep=[v for v in read('repeat.csv') if v['tag']=='677']
gate=[v for v in read('guard.csv') if v['tag']=='677']
fig,axes=plt.subplots(3,1,figsize=(10,7.7),sharex=True)
fig.patch.set_facecolor('#f9fbfd')
for letter,trial,color,mark in [('a','甲','#1e5493','o'),('b','乙','#c94828','x')]:
    a=[v for v in gate if v['arm']=='alternate-'+letter]
    xs=[20*int(v['age']) for v in a]
    axes[0].plot(xs,[float(v['observed_tilt']) for v in a],marker=mark,color=color,label='候选'+trial+'观测',lw=1.4)
    axes[0].plot(xs,[float(v['actual_tilt']) for v in a],ls='--',color=color,label='候选'+trial+'实际',lw=1.3)
    axes[1].plot([float(v['end_ms']) for v in rep],[100*float(v[letter+'_head']) for v in rep],marker=mark,color=color,lw=1.25,ms=4)
    axes[2].plot(xs,[100*float(v['head_bw']) for v in a],color=color,marker=mark,lw=1.25)
axes[0].axhline(19,color='#525a64',ls=':',label='19°交接上限')
axes[0].legend(loc='lower center',ncol=5,frameon=False,fontsize=10,bbox_to_anchor=(.5,1.03))
axes[0].set_ylabel('倾角（°）')
axes[1].set_ylabel('求解头部载荷（%体重）')
axes[2].set_ylabel('决策头部载荷（%体重）')
axes[1].axvspan(114,122,color='#f6c371',alpha=.35)
axes[1].text(118,axes[1].get_ylim()[1]*.91,'116–120ms',ha='center',fontsize=10,bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
for x,label,c in [(140,'乙接手','#c94828'),(180,'甲接手','#1e5493')]:
    axes[2].axvline(x,color=c,ls=':')
    axes[2].text(x+1,5,label,color=c)
for ax in axes:ax.grid(alpha=.18);ax.set_xlim(-2,200)
axes[2].set_xticks(np.arange(0,201,20));axes[2].set_xlabel('距677号第347步的时间（ms）')
fig.tight_layout()
fig.savefig(out/'head.png',dpi=148)
plt.close(fig)
solves=read('substeps.csv')
phases=read('phases.csv')
fig,axes=plt.subplots(2,1,figsize=(10,5.8),sharex=True)
fig.patch.set_facecolor('#f9fbfd')
for i,arm in enumerate(['alternate-a','alternate-b']):
    ax=axes[i]
    ticks=[r for r in solves if r['tag']=='297' and r['arm']==arm and 410<=int(r['k'])<=422]
    x=[int(v['k'])+int(v['ms_end'])/20 for v in ticks]
    ax.plot(x,[100*float(v['left']) for v in ticks],lw=1.5,color='#285684',marker='.',ms=6,label='每4ms求解载荷')
    vals=[r for r in phases if r['tag']=='297' and r['arm']==arm and r['side']=='left' and 410<int(r['k'])<=423]
    ax.scatter([int(v['k']) for v in vals],[100*float(v['next_load']) for v in vals],s=38,marker='x',color='#008565',label='下一拍重算载荷')
    ax.scatter([int(v['k']) for v in vals if not int(v['contact'])],[0 for v in vals if not int(v['contact'])],s=105,facecolors='none',edgecolors='#d44827',lw=2,label='左脚接触标志为0',zorder=4)
    ax.grid(alpha=.2);ax.set_ylabel('左脚载荷（%体重）')
    ax.set_title('297号候选'+'甲乙'[i],loc='left');ax.set_ylim(bottom=-6)
    ax.set_xticks(range(410,424))
axes[1].set_xlabel('控制步号（每步20ms）')
fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,frameon=False,loc='upper center')
fig.tight_layout(rect=(.01,0,.99,.94));fig.savefig(out/'phase.png',dpi=148)
