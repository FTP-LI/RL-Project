"""Render a comparison from the independently checked tables."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-second-spin'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
fig,ax=plt.subplots(2,2,figsize=(14,9))
fig.subplots_adjust(left=.08,right=.97,top=.855,bottom=.125,hspace=.50,wspace=.23)
fig.text(.08,.943,'677号  /  提醒出现时，还来得及保住150拍吗？',fontsize=19,color='#153851')
fig.text(.08,.898,'上排按第二段转速提醒对齐。两条橙色曲线为长中断，蓝绿线为原对照，紫线为新重放。下排使用原全批记录。',fontsize=12)
for a in ax.flat:
    a.grid(axis='y',color='#dfe7ef',lw=.8);a.set_axisbelow(True)
data=read('aligned.csv')
for label,run,color,name in [('ABBA','1-probe-a',orange,'72ms'),('ABBA','2-probe-a','#e19519','56ms'),('ABBA','2-baseline-a',blue,'未卸力'),('BAAB','1-probe-a',teal,'4ms'),('ABAB','2-probe-a',purple,'新重放')]:
    vals=[x for x in data if x['schedule']==label and x['arm']==run]
    if not vals:continue
    t=[int(x['ms']) for x in vals]
    for a,field in zip(ax[0],['gap','left']):
        a.plot(t,[float(x[field]) for x in vals],lw=2,color=color,label=name,marker='.',ms=6)
for a,title in zip(ax[0],['左膝观测角减上一拍目标（rad）','发令前左脚载荷占体重的比例']):
    a.axvline(0,c='#314963',ls=':',lw=1.3);a.set_xlabel('相对第二段提醒开始的时间（ms）')
    a.set_title(title,loc='left')
ax[0,0].axhline(.24,ls='--',c='#536779',lw=1.2)
ax[0,0].legend(ncol=3,fontsize=9,loc='lower left')
for a,w in zip(ax[1],['297','677']):
    for role,col,title in [('phase-a',blue,'甲'),('phase-b',orange,'乙')]:
        seq=[v for v in read('before.csv') if v['role']==role and v['world']==w and int(v['k'])>=370]
        t=[int(v['k']) for v in seq]
        for f,ls,alpha in [('actual','-',1.),('observed','--',.65)]:
            a.plot(t,[float(v[f]) for v in seq],color=col,ls=ls,alpha=alpha,lw=2 if f=='actual' else 1.35,label=title if f=='actual' else None)
        for r in seq:
            if int(r['signal']):a.scatter(int(r['k']),float(r['observed']),marker='o',s=55,color=col,edgecolor='white',zorder=4)
    a.axvspan(401,410,color='#ecf3f5');a.axvline(401,ls=':',c='#314963')
    a.axhline(1,ls='--',c='#546879');a.set_xlabel('控制步');a.set_xticks([370,375,380,385,390,395,401,405,410])
    a.set_title(w+'号双膝反馈  /  机身总转速（rad/s）',loc='left');a.legend(ncol=2,fontsize=10,loc='upper left')
fig.text(.08,.034,'下排实线为仿真真值，虚线为控制器收到的读数，圆点是第二次连续两拍读到超速。浅蓝色为第401步起的评分时段。',fontsize=11,color='#304968')
fig.savefig(out/'comparison.png',dpi=112)
