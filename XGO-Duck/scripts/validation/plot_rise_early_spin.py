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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-early-spin'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
fig,ax=plt.subplots(2,2,figsize=(14,9))
fig.subplots_adjust(left=.075,right=.97,top=.83,bottom=.105,hspace=.50,wspace=.23)
fig.text(.075,.935,'交接后转速升高，能预测第401步吗？',fontsize=20,color='#153851')
fig.text(.075,.885,'上排比较双膝反馈组。下排只看677号，虚线为两条同样触发提示、最后站满150拍的局部回放。',fontsize=12)
for a in ax.flat:
    a.grid(axis='y',alpha=.23)
    a.set_axisbelow(True)
tr=read('alignment.csv');pairs=read('pairs.csv')
def xy(rr,x,y):return [float(t[x]) for t in rr],[float(t[y]) for t in rr]
for key,label,col in [('297b','297乙',orange),('439a','439甲',purple),('439b','439乙','#976201'),('677a','677甲',blue),('677b','677乙',teal),('167b','167乙','#667686')]:
    rr=[r for r in tr if r['role']=='phase-'+key[-1] and r['world']==key[:-1]]
    for a,x,lo,hi in [(ax[0,0],'relative_ms',-100,100),(ax[0,1],'age',25,44)]:
        x1,y1=xy([t for t in rr if lo<=int(t[x])<=hi],x,'observed')
        a.plot(x1,y1,color=col,label=label,lw=2,ls='--' if key=='167b' else '-')
ax[0,0].axvline(0,color='0.5',ls=':')
ax[0,0].legend(ncol=3,fontsize=9,loc='upper left')
ax[0,1].axvline(40,color='0.5',ls=':')
ax[0,1].axhline(2,color='0.5',ls=':')
ax[0,1].text(40.3,6.35,'800ms')
for source,arm,label,color in [('knee-batch','phase-a','全批甲',blue),('knee-batch','phase-b','全批乙',teal),
                ('knee-phase','677-alternate-b','膝角交接回放',orange),('load-timing','677-alternate-b','载荷时序回放',purple)]:
    rr=[t for t in pairs if t['source']=='rise-'+source and t['arm']==arm and t['world']=='677' and int(t['k'])>=391]
    for a,y in [(ax[1,0],'actual'),(ax[1,1],'pitch')]:
        a.plot(*xy(rr,'k',y),lw=2,color=color,label=label,ls='-' if source=='knee-batch' else '--',marker='.',ms=7)
        a.set_xticks(range(391,402,2))
ax[1,0].axhline(1,color='0.5',ls=':')
ax[1,0].legend(fontsize=9,ncol=2,loc='upper left')
ax[1,0].set_ylim(0,4.2)
ax[1,1].axhline(0,color='0.5',ls=':')
ax[1,1].axvline(394,color='0.5',ls=':')
for a,title,x,y in zip(ax.flat,['第二次确认超速前后','交接后的第40拍','677号实际总转速','677号发令前的俯仰角速度读数'],
        ['相对确认时刻（ms）','距交接的拍数（每拍20ms）','控制步','控制步'],['观测转速','观测转速','实际转速','俯仰角速度']):
    a.set_title(title,loc='left',pad=11)
    a.set_xlabel(x);a.set_ylabel(y+'（rad/s）')
fig.savefig(out/'comparison.png',dpi=115)
