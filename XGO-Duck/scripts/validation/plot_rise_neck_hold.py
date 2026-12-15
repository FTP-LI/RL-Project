"""Plot archived observations. No physics or device I/O."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-neck-hold'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
traces=read('motion.csv')
checks=read('guards.csv')
scores=read('summary.csv')
fig,axes=plt.subplots(4,2,figsize=(13,10),gridspec_kw={'width_ratios':[1,1.28]})
colors=['#14776e','#249d93','#b9521c','#ed9146']
for i,(tag,name) in enumerate(zip(['297-low','297-high','439','677'],['297号低载','297号高载','439号','677号'])):
    a,b=axes[i]
    labels=[]
    group=sorted([r for r in scores if r['tag']==tag],key=lambda r:(r['arm'].startswith('alternate'),r['arm'][-1]))
    for j,s in enumerate(group):
        lab=('原' if j<2 else '试')+'甲乙'[j%2];labels.append(lab)
        pick=lambda seq:[r for r in seq if r['tag']==tag and r['arm']==s['arm']]
        pre=pick(checks)[:12]
        for r in pre:
            col={'entry':'#215284','minimum':'#aebfc9','active':'#c3ebe3','guard':'#efac60'}[r['phase']]
            k=int(r['k']);a.barh(j,1,left=k-.5,height=.83,color=col)
            label='头' if r['guards']=='head' else '多' if '+' in r['guards'] else '倾' if r['guards'] else ''
            if r['phase']=='entry':label='接'
            if r['phase']=='active':label=''
            a.text(k,j,label,va='center',ha='center',color='white' if label=='接' else '#26374a',fontsize=9)
        sub=[r for r in pick(traces) if int(r['k'])<=435]
        b.plot([int(r['k']) for r in sub],[float(r['speed']) for r in sub],lw=1.8,
               color=colors[j],ls='--' if j%2 else '-',label=lab+' '+s['stable']+'/150')
    ticks=[int(r['k']) for r in pre]
    a.set(xticks=ticks,yticks=list(range(4)),yticklabels=labels,ylim=(3.5,-.5),xlim=(ticks[0]-.5,ticks[-1]+.5))
    a.set_title(name,loc='left',fontsize=12,fontweight='bold')
    b.axvspan(401,435,color='#ebf0f5',zorder=-1)
    b.axhline(1,color='#364e67',linestyle=':',lw=1)
    b.set(xlim=(345,435),ylim=(0,max(1.2,1.08*max(float(r['speed']) for r in traces if r['tag']==tag and int(r['k'])<=435))),ylabel='转速（rad/s）')
    b.legend(fontsize=9,frameon=False,loc='lower left',bbox_to_anchor=(0,1.0),ncol=4,columnspacing=1,handlelength=2,borderaxespad=0)
    b.grid(axis='y',alpha=.16)
    a.tick_params(length=0,labelsize=10)
for ax in axes[-1]:ax.set_xlabel('控制步号（每步20ms）')
fig.suptitle('颈部保持一拍实测角后的交接与持稳',y=.987,fontsize=18,fontweight='bold')
fig.text(.5,.942,'左图　灰色为最短等待，橙色为保护条件未满足，深蓝为交接。头为头部接触，倾为倾角超限，多为两者同时出现。',ha='center',fontsize=11)
fig.text(.5,.917,'右图　第401步开始评分，虚线水平线为1rad/s。图例给出第401至550步的合格拍数。',ha='center',fontsize=11)
fig.subplots_adjust(top=.865,bottom=.07,left=.068,right=.976,wspace=.20,hspace=.65)
fig.savefig(out/'handoff.png',dpi=130)

data=read('response.csv')
fig,axes=plt.subplots(3,3,figsize=(12.6,8.4),sharey='row')
fig.patch.set_facecolor('#f9fbfd')
for j,(tag,title) in enumerate([('297-low','297号低载'),('297-high','297号高载'),('439','439号')]):
    a,b,c=axes[:,j]
    for mode,arm,name,clr,mark in [('hold','original-a','本轮原控制甲','#15685f','o'),('tick','alternate-a','上轮单刻度甲','#6967a4','s'),('hold','alternate-a','本轮实测角甲','#cc5924','^')]:
        group=[z for z in data if z['mode']==mode and z['arm']==arm and z['tag']==tag]
        assert len(group)==3
        for ax,key,scale in [(a,'offset_from_stop',1),(b,'torque',1),(c,'head_bw',100)]:
            ax.plot([int(z['issued_ms' if ax==a else 'ms']) for z in group],[float(z[key])*scale for z in group],
                 marker=mark,color=clr,label=name,linewidth=2,markersize=6,alpha=.93)
    a.set_title(title,fontweight='bold',fontsize=13,pad=8)
    a.set_xlabel('指令发出（ms）');c.set_xlabel('响应时刻（ms）')
    for ax in (a,b,c):
        ax.set_xticks([0,20,40] if ax==a else [20,40,60]);ax.margins(x=.10,y=.14);ax.grid(axis='y',alpha=.17)
        ax.axhline(0,lw=.7,color='#85999d')
axes[0,0].set_ylabel('目标高于下限（rad）')
axes[1,0].set_ylabel('颈部力矩（N·m）')
axes[2,0].set_ylabel('头部载荷（体重百分比）')
fig.suptitle('第一拍改了目标，下一拍发生了什么？',fontsize=17,fontweight='bold',y=.97)
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,.928))
fig.text(.5,.853,'每列为同一初始快照。上排按指令发出时间排列，中、下排按每拍末端测量时间排列。',ha='center',fontsize=11)
fig.subplots_adjust(left=.105,right=.97,bottom=.09,top=.77,hspace=.51,wspace=.16)
fig.savefig(out/'response.png',dpi=135)
