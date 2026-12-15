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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-entry-ankle'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
samples=read("motion.csv")
scores=read('summary.csv')
tags=['297','677','346','439']
colors=['#147465','#267067','#c35621','#c35621']
names=['原甲','原乙','试甲','试乙']
arms=['original-a','original-b','alternate-a','alternate-b']
fig,axs=plt.subplots(4,3,figsize=(13,10.5),sharex='col',gridspec_kw={'width_ratios':[1,1,1.2]})
fig.patch.set_facecolor('#f9fbfd')
for i,tag in enumerate(tags):
    a,b,c=axs[i]
    for j,arm in enumerate(arms):
        score=next(x for x in scores if x['arm']==arm and x['tag']==tag)
        group=[x for x in samples if x['tag']==tag and x['arm']==arm]
        points=group[:6]
        t=[int(x['ms']) for x in points]
        sty=dict(color=colors[j],lw=1.7,ls='--' if j%2 else '-',alpha=.87)
        a.plot(t,[float(x['right_bw'])*100 for x in points],marker='.' if j%2 else 'o',ms=4,**sty)
        b.plot(t,[1000*(float(x['knee'])-float(points[0]['knee'])) for x in points],marker='.' if j%2 else 'o',ms=4,**sty)
        post=[x for x in group if int(x['k'])>=401]
        assert len(post)==150
        c.plot([int(x['k']) for x in post],[float(x['speed']) for x in post],label=names[j]+' '+score['stable'],**sty)
    match=score['trigger']=='1'
    a.set_ylabel(tag+'号 · '+('半幅' if match else '未触发')+'\n体重百分比')
    b.set_ylabel('右膝角变化（毫弧度）')
    c.set_ylabel('转速（rad/s）')
    c.axhline(1,color='#688093',lw=1,ls=':')
    c.legend(ncol=4,fontsize=8.4,columnspacing=.65,handlelength=1.1,handletextpad=.25,frameon=False,loc='lower left',bbox_to_anchor=(-.02,1.01),borderaxespad=0)
    c.set(xlim=(401,550),xticks=[401,450,500,550])
    for ax in (a,b):
        ax.axvspan(0,20,color='#f9e3a2',zorder=0,alpha=.43)
        ax.set_xticks(range(0,101,20))
    for ax in (a,b,c):ax.grid(axis='y',alpha=.18)
for ax in axs[-1,:2]:ax.set_xlabel('接手后时间（ms）')
axs[-1,2].set_xlabel('持稳评分步号')
fig.suptitle('接手时减少右踝下调量，右膝和持稳如何变化？',y=.985,fontweight='bold',fontsize=17)
fig.text(.5,.934,'绿色为原控制，橙色为候选。实线为甲，虚线为乙。左栏看右脚载荷，中栏看右膝实测角，右栏图例为150拍中合格的拍数。',ha='center')
fig.subplots_adjust(top=.868,bottom=.07,left=.08,right=.98,wspace=.32,hspace=.45)
fig.savefig(out/'handoff.png',dpi=122)

data=read('rotation.csv')
fig,axs=plt.subplots(3,2,figsize=(12.8,8.6),sharex=True,sharey='row')
fig.patch.set_facecolor('#f9fbfd')
for col,tag in enumerate(['677','297']):
    a,b,c=axs[:,col]
    for j,arm in enumerate(arms):
        pts=[r for r in data if r['tag']==tag and r['arm']==arm]
        x=[int(r['k']) for r in pts]
        sty=dict(color=colors[j],lw=1.9,ls='--' if j%2 else '-',alpha=.93,label=names[j])
        a.plot(x,[float(r['left_command']) for r in pts],**sty)
        b.plot(x,[float(r['spin']) for r in pts],**sty)
        c.plot(x,[100*float(r['left_bw']) for r in pts],**sty)
        miss=[int(r['k']) for r in pts if r['left']=='0']
        if miss:c.scatter(miss,[-1-2*j]*len(miss),s=11,color=colors[j],zorder=4)
    for ax in (a,b,c):
        ax.set_xlim(372,401);ax.set_xticks([372,377,381,385,389,393,397,401])
        ax.axvline(377,ls=':',color='#6e7a85',lw=1)
        ax.grid(axis='y',alpha=.15)
    for k in [-1,1]:b.axhline(k,ls=':',color='#977007',lw=1)
    a.set_title(tag+'号',loc='left',fontweight='bold')
    c.set_xlabel('控制步号（每步20ms）')
axs[0,0].set_ylabel('左髋偏航目标增量（rad）')
axs[1,0].set_ylabel('绕竖直轴转速（rad/s）')
axs[2,0].set_ylabel('左脚载荷（体重百分比）')
fig.suptitle('站立接手后，先快速旋转还是先失去左脚接触？',y=.978,fontweight='bold',fontsize=17)
fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(.5,.932))
fig.text(.5,.85,'竖虚线为25拍混合结束，横虚线标出±1rad/s。下排零线以下的点表示左脚失去接触，点的高度仅为区分各遍。',ha='center')
fig.subplots_adjust(left=.10,right=.98,top=.785,bottom=.09,hspace=.20,wspace=.1)
fig.savefig(out/'spin.png',dpi=120)
